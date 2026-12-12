"""Compare a fixed and support-gated resumption ramp on unseen paired episodes."""

import argparse
import csv
import gzip
import json
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from collect_offline import sensor_groups
from record_rollout import (
    ENV_ID, LOSS_SAMPLES, MIN_SUPPORTING_FINGERS, STABLE_SAMPLES, assert_replay, assert_shared_prefix, support_events,
)
from run_closed_loop import FRAME_COLUMNS, RECOVERY_SPEED_M_S, write_summary
from run_pause_regrasp import (
    ACTUATORS, CASES, EXTRA_COLUMNS, FLEX_GAIN_PER_STEP, FLEX_MAX, STEPS, Drive, Pulse,
    TurnController, log_episode, run_episode,
)


SEEDS = tuple(range(720, 792))
METHODS = ("baseline", "feedback", "ramp", "guarded")
RAMP_STEPS = 8
RETAIN_STEPS = 4
RELAPSE_STEPS = 8
RAMP_COLUMNS = ("turn_scale", "regrasp_command", "ramp_progress", "ramp_wait", "relapse_onset")


class RampController(TurnController):
    def __init__(self, *args, strategy, **kwargs):
        super().__init__(*args, **kwargs)
        self.strategy = strategy
        self.progress = self.wait_steps = 0
        self.completion_frame = None
        self.release_step = None
        self.scales, self.closures, self.progress_trace, self.wait_trace = [], [], [], []

    def resume_controls(self, frame, settled, mode):
        if self.strategy == "baseline" or self.progress >= RAMP_STEPS:
            return super().resume_controls(frame, settled, mode)
        if self.release_step is None:
            self.release_step = self.closure / (RAMP_STEPS - RETAIN_STEPS)
        if self.strategy == "guarded" and not settled:
            self.wait_steps += 1
            return 0.0, min(FLEX_MAX, self.closure + FLEX_GAIN_PER_STEP), "resume_wait"
        self.progress += 1
        if self.progress == RAMP_STEPS:
            self.completion_frame = frame
        closure = self.closure if self.progress <= RETAIN_STEPS else max(0.0, self.closure - self.release_step)
        return self.progress / RAMP_STEPS, closure, "resume_ramp"

    def __call__(self, tactile, action):
        # A guard step and a pause both suppress changes to the turning command.
        action = super().__call__(tactile, action)
        mode = self.modes[-1]
        if mode == "resume_ramp":
            scale = self.progress / RAMP_STEPS
        else:
            scale = float(mode in ("turn", "resume"))
        self.scales.append(scale)
        self.closures.append(self.closure)
        self.progress_trace.append(self.progress if self.resume_frame is not None else -1)
        self.wait_trace.append(mode == "resume_wait")
        return action


def episode_for(env, seed, hold, method, drive, groups, actuators, start, pulse, *, reset_scene=None):
    action_method = "feedback" if method == "feedback" else "regrasp"
    return run_episode(env, seed, hold, action_method, drive, groups, actuators, start, pulse,
                       controller=partial(RampController, strategy=method), reset_scene=reset_scene)


def record_episode(output, writer, seed, condition, method, start, pulse, episode):
    run, agent, _ = episode
    support, losses = support_events(run.contact_forces)
    relapse = np.zeros(len(losses), dtype=bool)
    at_resume = agent.resume_frame
    if at_resume is not None:
        relapse[at_resume + 1:] = losses[at_resume + 1:]
    early = False
    if at_resume is not None:
        early = bool(np.any(relapse[at_resume + 1:at_resume + RELAPSE_STEPS + 1]))
    extras = dict(zip(RAMP_COLUMNS, (np.r_[agent.scales, np.nan], np.r_[agent.closures, np.nan],
                                     np.r_[agent.progress_trace, np.nan], np.r_[agent.wait_trace, False], relapse)))
    row = log_episode(output, writer, seed, condition, method, start, pulse, episode, extra_signals=extras)
    observed_window = at_resume is not None and at_resume + RELAPSE_STEPS + LOSS_SAMPLES - 1 < len(losses)
    stable_waits = np.asarray(agent.wait_trace) & (support[:-1] >= MIN_SUPPORTING_FINGERS) & (
        np.asarray(agent.speeds) <= RECOVERY_SPEED_M_S
    )
    row.update(ramp_completion_frame=agent.completion_frame, ramp_wait_steps=agent.wait_steps,
               relapse_window_observed=observed_window, stable_wait_steps=int(stable_waits.sum()),
               relapse_within_8=early, relapse_after_resume=bool(np.any(relapse)),
               first_relapse_frame=int(np.flatnonzero(relapse)[0]) if np.any(relapse) else None)
    return row


def plot_relapse_example(output, rows):
    by_id = {(row["seed"], row["condition"], row["method"]): row for row in rows}
    possible = [row for row in rows if row["method"] == "guarded" and row["condition"] == "upward"
                and row["resume_frame"] is not None]
    if not possible:
        possible = [row for row in rows if row["method"] == "guarded" and row["condition"] == "upward"]
    # Prefer a case where the guarded ramp changes an early relapse, then one where the guard actually waits.
    candidate = next((row for row in possible if row["relapse_within_8"] !=
                      by_id[(row["seed"], row["condition"], "baseline")]["relapse_within_8"]), None)
    if candidate is None:
        candidate = next((row for row in possible if row["ramp_wait_steps"] > 0), possible[0])
    seed, condition = candidate["seed"], candidate["condition"]
    fig = Figure(figsize=(9, 6), layout="constrained")
    fig.suptitle(f"Volver a girar tras el pulso ascendente · semilla {seed}")
    support_ax, scale_ax, angle_ax = fig.subplots(3, 1, sharex=True)
    for method, label, color, line in (("baseline", "Reanudación anterior", "#374151", "--"),
                                       ("ramp", "Rampa fija", "#a34c1b", "-"),
                                       ("guarded", "Rampa con apoyo", "#087a68", "-")):
        row = by_id[(seed, condition, method)]
        with np.load(output / row["trace"]) as data:
            frames = np.arange(len(data["time_s"]))
            support_ax.step(frames, data["supporting_fingers"], where="mid", label=label, color=color, linestyle=line)
            scale_ax.step(frames, data["turn_scale"], where="post", color=color, linestyle=line)
            angle_ax.plot(frames, data["yaw_error_deg"], color=color, linestyle=line)
            points = data["relapse_onset"]
            support_ax.scatter(frames[points], data["supporting_fingers"][points], marker="x", color=color, zorder=5)
    for axis in (support_ax, scale_ax, angle_ax):
        start = candidate["pulse_start_action"]
        axis.axvspan(start, start + candidate["pulse_duration_steps"], color="#63778e", alpha=.15)
        if candidate["resume_frame"] is not None:
            axis.axvline(candidate["resume_frame"], linestyle=":", color=".45")
        axis.grid(alpha=.21)
    start = candidate["pulse_start_action"]
    angle_ax.set_xlim(max(0, start - 4), STEPS)
    support_ax.legend(loc="upper right", fontsize=9)
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    support_ax.set_ylabel("Dedos en apoyo")
    scale_ax.set_ylabel("Fracción del giro\nhabilitada")
    scale_ax.set_ylim(-.05, 1.15)
    angle_ax.set_ylabel("Error de giro (°)")
    angle_ax.set_xlabel("Fotograma")
    fig.savefig(output / "example-resumption.png", dpi=150)
    return {"seed": seed, "condition": condition, "resume_frame": candidate["resume_frame"], "path": "example-resumption.png"}


def summarize(output, rows, audit):
    report = write_summary(output, rows, policies=METHODS, conditions=CASES)
    for condition in CASES:
        groups = {method: {row["seed"]: row for row in rows if row["condition"] == condition and row["method"] == method}
                  for method in METHODS}
        paired = [seed for seed, row in groups["baseline"].items() if row["resume_frame"] is not None]
        full_window = [seed for seed in paired if groups["baseline"][seed]["relapse_window_observed"]]
        report[condition]["common_resumed"] = len(paired)
        report[condition]["common_resumed_with_full_window"] = len(full_window)
        seeds = sorted(groups["baseline"])
        rng = np.random.default_rng(81490)
        joint_sample = rng.integers(0, len(seeds), size=(5000, len(seeds)))
        relapse_sample = rng.integers(0, len(full_window), size=(5000, len(full_window))) if full_window else None
        for method, group in groups.items():
            metrics = report[condition]["methods"][method]
            joint = np.array([group[s]["recovery_and_goal"] for s in seeds], dtype=int)
            joint_diff = joint - np.array([groups["baseline"][s]["recovery_and_goal"] for s in seeds])
            metrics.update(joint_recovery_goal=int(joint.sum()), joint_delta=float(joint_diff.mean()),
                           joint_delta_ci_95=np.quantile(joint_diff[joint_sample].mean(axis=1), [.025, .975]).tolist(),
                           ever_resumed=sum(row["resume_frame"] is not None for row in group.values()),
                           completed_ramp=sum(row["ramp_completion_frame"] is not None for row in group.values()),
                           waited_during_ramp=sum(row["ramp_wait_steps"] > 0 for row in group.values()),
                           wait_steps=sum(row["ramp_wait_steps"] for row in group.values()),
                           wait_steps_with_stable_simulator_grasp=sum(row["stable_wait_steps"] for row in group.values()))
            if method == "feedback":
                continue
            if any(group[s]["resume_frame"] != groups["baseline"][s]["resume_frame"] for s in seeds):
                raise RuntimeError("The regrasp controllers must enter the resumption phase at the same frame")
            relapse = np.array([group[s]["relapse_within_8"] for s in full_window], dtype=int)
            metrics["relapse_within_8"] = int(relapse.sum())
            metrics["relapse_any_after_resume"] = sum(group[s]["relapse_after_resume"] for s in paired)
            if relapse_sample is not None:
                diff = relapse - np.array([groups["baseline"][s]["relapse_within_8"] for s in full_window])
                metrics["early_relapse_delta"] = float(diff.mean())
                metrics["early_relapse_delta_ci_95"] = np.quantile(diff[relapse_sample].mean(axis=1), [.025, .975]).tolist()
    report["audit"] = {**audit, "illustrative_episode": plot_relapse_example(output, rows)}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/pause-regrasp-v2"))
    parser.add_argument("--output", type=Path, default=Path("runs/resume-ramp-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    frozen = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if set(SEEDS) & (set(frozen["development_seeds"]) | set(frozen["evaluation_seeds"])):
        raise ValueError("Every ramp evaluation must use a new seed")
    drive = Drive(**frozen["drive"])
    pulses = {case: Pulse(**frozen["cases"][case]) for case in CASES}
    earliest, latest = frozen["pulse_start_action_range"]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "traces").mkdir()
    protocol = {"previous_run": str(args.previous.resolve()), "frozen": frozen, "seeds": SEEDS,
                "methods": {"baseline": "Previous regrasp with abrupt return to full turning command",
                            "feedback": "Turning without intervention", "ramp": "Fixed eight-step ramp",
                            "guarded": "Eight stable steps, with halted drive and increased closure during instability"},
                "ramp_steps": RAMP_STEPS, "retain_grip_steps": RETAIN_STEPS, "relapse_window_steps": RELAPSE_STEPS,
                "schedule_rng_suffix": 7}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    rows, exclusions = [], []
    replays = 0
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        with gzip.open(args.output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *RAMP_COLUMNS])
            writer.writeheader()
            for seed in SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
                start = int(rng.integers(earliest, latest + 1))
                control = episode_for(env, seed, hold, "feedback", drive, groups, actuators, start, pulses["control"])
                support = support_events(control[0].contact_forces)[0][start - STABLE_SAMPLES + 1:start + 1]
                if len(support) != STABLE_SAMPLES or np.any(support < MIN_SUPPORTING_FINGERS):
                    exclusions.append({"seed": seed, "pulse_start_action": start, "support_counts": support.tolist()})
                    continue
                verify = not rows
                for case, pulse in pulses.items():
                    for method in METHODS:
                        episode = control if case == "control" and method == "feedback" else episode_for(
                            env, seed, hold, method, drive, groups, actuators, start, pulse,
                        )
                        run, agent, _ = episode
                        if method == "baseline":
                            reference, original_agent = run, agent
                        if method in ("ramp", "guarded"):
                            first_resume = original_agent.resume_frame
                            if agent.resume_frame != first_resume or agent.pause_frame != original_agent.pause_frame:
                                raise RuntimeError("Pausing and first resumption must be paired across the three policies")
                            assert_shared_prefix(reference, run, first_resume if first_resume is not None else len(run.actions))
                            end = first_resume if first_resume is not None else len(run.actions)
                            np.testing.assert_array_equal(reference.actions[:end], run.actions[:end])
                        if method == "feedback":
                            assert_shared_prefix(control[0], run, start)
                        if verify:
                            replay, repeat_agent, _ = episode_for(env, seed, hold, method, drive, groups, actuators, start, pulse)
                            assert_replay(run, replay)
                            np.testing.assert_array_equal(agent.modes, repeat_agent.modes)
                            np.testing.assert_array_equal(agent.scales, repeat_agent.scales)
                            replays += 1
                        rows.append(record_episode(args.output, writer, seed, case, method, start, pulse, episode))
    finally:
        env.close()
    summarize(args.output, rows, {"excluded": exclusions, "deterministic_replays": replays})
    print(f"Completed {len(rows)} paired trials with {replays} deterministic replay checks.")


if __name__ == "__main__":
    main()
