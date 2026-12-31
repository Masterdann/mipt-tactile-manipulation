"""Replay the four lost rescues with regrasp at the original alarm plus 0, 1 or 2 frames."""

import argparse
import csv
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from record_rollout import MIN_SUPPORTING_FINGERS, TOUCH_CHANNELS
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRAME_FIELDS, PROFILES, STEP_S, STEPS,
    DoseController, Drive, Pulse, controller_from, log_trial, matched_reset, read_json,
    run_episode, sensor_groups, verify_pair, write_json, write_rows,
)
from run_closed_loop import DROP_DEPTH_M, RECOVERY_STEPS


ARMS = {
    "continue": (None, "Seguir girando", "#475569"),
    "immediate": (0, "Inmediato", "#2563eb"),
    "delay_1": (1, "+1 cuadro", "#0f766e"),
    "delay_2": (2, "+2 cuadros", "#a14b1d"),
}
EXTRAS = ("original_alarm", "frames_from_alarm", "maneuver_start", "maneuver_started",
          "sum_of_digit_peaks_n", *(f"peak_{digit}_n" for digit in ACTUATORS))
CASES = {7181, 7231, 7243, 7261}


class DelayedDoseController(DoseController):
    def __init__(self, *args, delay, **kwargs):
        super().__init__(*args, **kwargs)
        self.delay = delay
        self.scheduled_pause = None

    def should_start_pause(self, frame, alarm):
        if alarm:
            assert self.scheduled_pause is None
            self.scheduled_pause = frame + self.delay
        return super().should_start_pause(frame, frame == self.scheduled_pause)


def load_cases(source):
    with (source / "comparisons.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["rescue_lost"] == "True"]
    assert len(rows) == len(CASES) and {int(row["seed"]) for row in rows} == CASES
    return sorted(rows, key=lambda row: int(row["seed"]))


def check_wait(episode, continued, alarm, delay):
    run, agent, _ = episode
    reference, reference_agent, _ = continued
    start = alarm + delay
    assert agent.pause_frame == start
    assert np.flatnonzero(agent.alarms).tolist() == [alarm]
    np.testing.assert_array_equal(agent.alarms, reference_agent.alarms)
    np.testing.assert_array_equal(run.applied_force, reference.applied_force)
    for key in ("states", "poses", "contact_forces"):
        np.testing.assert_array_equal(getattr(run, key)[:start + 1], getattr(reference, key)[:start + 1], err_msg=key)
    np.testing.assert_array_equal(run.actions[:start], reference.actions[:start])
    assert not np.array_equal(run.actions[start], reference.actions[start])


def replay_case(env, output, source, prior, row, writer):
    seed, friction, profile_name = int(row["seed"]), float(row["friction"]), row["condition"]
    alarm, pulse_start = int(row["first_alarm_frame"]), int(row["pulse_start_action"])
    folder = output / f"mu-{friction:.2f}"
    (folder / "traces").mkdir(parents=True, exist_ok=True)
    profile = PROFILES[profile_name]
    pulse = Pulse(DIRECTION, 0., len(profile))
    reset = matched_reset(env.unwrapped.model, friction)
    groups = sensor_groups(env.unwrapped)
    actuators = {digit: env.unwrapped.model.actuator(name).id for digit, name in ACTUATORS.items()}
    hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
    controller = controller_from(prior)
    trials = {}
    for arm, (delay, _, _) in ARMS.items():
        factory = controller if delay is None else partial(DelayedDoseController, delay=delay, **controller.keywords)
        trials[arm] = run_episode(env, seed, hold, "feedback" if delay is None else "regrasp",
                                  Drive(**prior["drive"]), groups, actuators, pulse_start, pulse,
                                  controller=factory, reset_scene=reset, pulse_profile_n=profile)
    force = np.zeros(STEPS)
    force[pulse_start:pulse_start + len(profile)] = profile
    assert verify_pair(trials["continue"], trials["immediate"], force) == alarm
    results = []
    for arm, (delay, _, _) in ARMS.items():
        trial = trials[arm]
        if delay is not None:
            check_wait(trial, trials["continue"], alarm, delay)
        run, agent, _ = trial
        frames = np.arange(len(run.time))
        tactile = run.states[:, -TOUCH_CHANNELS:]
        peaks = {digit: tactile[:, groups[digit]].max(axis=1) for digit in ACTUATORS}
        extra = {
            "original_alarm": frames == alarm, "frames_from_alarm": frames - alarm,
            "maneuver_start": frames == agent.pause_frame,
            "maneuver_started": frames >= agent.pause_frame if agent.pause_frame is not None else np.zeros(len(frames), bool),
            "sum_of_digit_peaks_n": sum(peaks.values()),
            **{f"peak_{digit}_n": values for digit, values in peaks.items()},
        }
        result = log_trial(folder, writer, seed, friction, profile_name, arm, pulse, trial, alarm,
                           start=pulse_start, profile=profile, extra_signals=extra)
        with np.load(output / result["trace"]) as trace:
            if arm in ("continue", "immediate"):
                archive_key = "trace_continue" if arm == "continue" else "trace_intervene"
                with np.load(source / row[archive_key]) as archived:
                    for key in archived.files:
                        np.testing.assert_array_equal(trace[key], archived[key], err_msg=f"{seed} {arm} {key}")
            supports = trace["supporting_fingers"]
            below = np.flatnonzero((frames >= alarm) & (supports < MIN_SUPPORTING_FINGERS))
            confirmed = np.flatnonzero(trace["drop_confirmed_at_frame"])
            assert bool(confirmed.size) == result["dropped"]
            result.update(
                delay_frames=delay, first_low_support_offset=int(below[0]) - alarm if below.size else None,
                first_drop_confirmation_offset=int(confirmed[0]) - alarm if confirmed.size else None,
                low_support_frames_first_12_after_alarm=int((supports[alarm + 1:alarm + RECOVERY_STEPS + 1]
                                                              < MIN_SUPPORTING_FINGERS).sum()),
            )
        results.append(result)
    return results


def plot(output, results):
    fig = Figure(figsize=(10.5, 9.5), layout="constrained")
    axes = fig.subplots(len(CASES), 2, sharex=True)
    last_drop = max(row["first_drop_confirmation_offset"] for row in results
                    if row["first_drop_confirmation_offset"] is not None)
    for index, seed in enumerate(sorted(CASES)):
        support_ax, height_ax = axes[index]
        for row in (result for result in results if result["seed"] == seed):
            name, color = ARMS[row["method"]][1:]
            with np.load(output / row["trace"]) as trace:
                offsets = trace["frames_from_alarm"]
                support = trace["supporting_fingers"]
                height = 100 * trace["height_above_palm_m"]
                style = "--" if row["method"] == "continue" else "-"
                support_ax.step(offsets, support, where="post", label=name, color=color, linestyle=style)
                height_ax.plot(offsets, height, color=color, linestyle=style)
                starts = trace["maneuver_start"]
                support_ax.scatter(offsets[starts], support[starts], color=color, s=22, zorder=4)
                drop = row["first_drop_confirmation_offset"]
                if drop is not None:
                    height_ax.scatter(drop, height[offsets == drop], marker="x", color=color, zorder=4)
        support_ax.set_ylabel(f"Semilla {seed}\nDedos con apoyo")
        support_ax.set_yticks(np.arange(5))
        support_ax.set_ylim(-.2, 4.2)
        height_ax.set_ylabel("Altura relativa (cm)")
        height_ax.axhline(-100 * DROP_DEPTH_M, color="0.5", linestyle=":", linewidth=1)
        for ax in (support_ax, height_ax):
            ax.axvline(0, color="0.5", linestyle=":", linewidth=1)
            ax.grid(axis="y", alpha=.2)
            ax.set_xlim(-2, last_drop + 3)
    axes[0, 0].set_title("Apoyo físico · punto en el inicio del reajuste")
    axes[0, 1].set_title("Altura del cubo · cruz al confirmarse la caída")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    for ax in axes[-1, :]:
        ax.set_xlabel("Cuadros desde la alarma (40 ms por cuadro)")
    fig.savefig(output / "delayed-regrasp-by-frame.png", dpi=165)


def evaluate(output, source, reference):
    cases = load_cases(source)
    prior = read_json(reference / "protocol.json")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "sources": {"archived_rescues": str(source), "controller": str(reference)}, "environment": ENV_ID,
        "step_s": STEP_S, "terminal_frame": STEPS, "cases": [
            {key: row[key] for key in ("seed", "friction", "condition", "pulse_start_action", "first_alarm_frame")}
            for row in cases
        ],
        "delays": {arm: delay for arm, (delay, _, _) in ARMS.items()},
        "rule": "Keep the original detector event and continue normally until the chosen pause frame. "
                "Start the same regrasp and verified ramp there.",
        "primary": "Terminal confirmed drop in the four fixed paired cases, without extrapolating.",
        "stability_deadline_frames_from_pulse": RECOVERY_STEPS,
    })
    gym.register_envs(gymnasium_robotics)
    results = []
    with (output / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(*FRAME_FIELDS, *EXTRAS))
        writer.writeheader()
        for row in cases:
            env = gym.make(ENV_ID)
            try:
                results.extend(replay_case(env, output, source, prior, row, writer))
            finally:
                env.close()
    write_rows(output / "episodes.csv", results)
    plot(output, results)
    write_json(output / "summary.json", {
        "cases": len(cases), "trajectories": len(results), "archive_bit_exact_trajectories": len(cases) * 2,
        "frames": len(results) * (STEPS + 1),
        "by_arm": {arm: {
            "drops": sum(row["dropped"] for row in results if row["method"] == arm),
            "stable_by_pulse_480_ms": sum(row["recovered_by_deadline"] for row in results if row["method"] == arm),
            "retained_rescues": [row["seed"] for row in results if row["method"] == arm and not row["dropped"]],
        } for arm in ARMS},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/support-gap-gate-v1"))
    parser.add_argument("--reference", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/lost-rescue-delay-v1"))
    args = parser.parse_args()
    evaluate(args.output, args.source, args.reference)
