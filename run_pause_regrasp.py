"""Calibrate palm-relative yaw feedback and compare pausing with active regrasp."""

import argparse
import csv
import gzip
import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from collect_offline import sensor_groups
from record_rollout import (
    ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES, SUPPORT_THRESHOLD_N,
    assert_replay, assert_shared_prefix, collect, support_events,
)
from run_closed_loop import FRAME_COLUMNS, RECOVERY_SPEED_M_S, TARGET_DEG, write_summary, write_trial
from run_pilot import finger_maneuver
from run_selective_recovery import ACTUATORS


DEV_SEEDS = tuple(range(600, 612))
TEST_SEEDS = tuple(range(640, 688))
METHODS = ("baseline", "feedback", "pause", "regrasp")
CASES = ("control", "lateral", "upward", "outward")
STEPS = 85
SPEED_WHEN_WEAK_M_S = 0.035
SPEED_HIGH_M_S = 0.09
RISK_FRAMES = 2
PAUSE_MIN = 3
PAUSE_LIMIT = 10
FLEX_GAIN_PER_STEP = .045
FLEX_MAX = .18
RESUME_BLEND_STEPS = 4
EXTRA_COLUMNS = ("mode", "tactile_supporting_fingers", "online_palm_yaw_deg", "online_relative_speed_m_s",
                 "force_world_y_n", "force_world_z_n")


@dataclass(frozen=True)
class Drive:
    digit: str
    sign: int
    gain: float


@dataclass(frozen=True)
class Pulse:
    direction: tuple
    strength: float
    duration: int


def next_drive_value(drive, value, yaw, *, negative_limit=.45):
    error = (TARGET_DEG - yaw + 180) % 360 - 180
    increment = np.clip(drive.gain * error, -.035, .035)
    return np.clip(value + increment, -negative_limit, .45)


CONTROL = Pulse((1.0, 0.0, 0.0), 0.0, 2)
LATERAL = Pulse((1.0, 0.0, 0.0), 1.15, 2)
DIRECTIONS = {"upward": (0.0, 0.0, 1.0), "outward": (0.0, -0.8, 0.6)}
PULSE_GRID = ((1.5, 2), (2.5, 2), (4.0, 2), (4.0, 4), (6.0, 4))


class PalmYaw:
    """Measure cube yaw change with palm rotation removed in the reference world axes."""

    def __init__(self, palm, cube):
        self.palm_ref = palm.copy()
        self.cube_ref_inverse = np.empty(4)
        mujoco.mju_negQuat(self.cube_ref_inverse, cube)
        self.palm_inverse = np.empty(4)
        self.transform = np.empty(4)
        self.delta_cube = np.empty(4)
        self.rotation = np.empty(4)

    def __call__(self, palm, cube):
        mujoco.mju_negQuat(self.palm_inverse, palm)
        mujoco.mju_mulQuat(self.transform, self.palm_ref, self.palm_inverse)
        mujoco.mju_mulQuat(self.delta_cube, cube, self.cube_ref_inverse)
        mujoco.mju_mulQuat(self.rotation, self.transform, self.delta_cube)
        w, x, y, z = self.rotation
        return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


class TurnController:
    pause_min_steps = PAUSE_MIN

    def __init__(self, raw, method, drive, groups, actuators):
        self.data = raw.data
        self.palm = raw.model.body("robot0:palm").id
        self.cube = raw.model.body("object").id
        self.actuators = actuators
        self.actuator = actuators["th"]
        self.dt = raw.model.opt.timestep * raw.n_substeps
        self.method, self.drive = method, drive
        self.groups = [groups[digit] for digit in ACTUATORS]
        self.ref = self.previous_position = None
        self.drive_value = 0.0
        self.support_streak = self.risk_streak = self.resume_streak = 0
        self.armed = False
        self.alerted = False
        self.pause_frame = self.resume_frame = self.timeout_frame = None
        self.last_good = np.zeros(len(self.groups))
        self.regrasp_joints = ()
        self.closure = 0.0
        self.scores, self.gates, self.alarms, self.nominal = [], [], [], []
        self.modes, self.counts, self.yaws, self.speeds = [], [], [], []

    def resume_controls(self, frame, settled, mode):
        return 1.0, max(0.0, self.closure - FLEX_MAX / RESUME_BLEND_STEPS), mode

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        return speed, bool(gate and self.risk_streak >= RISK_FRAMES)

    def should_start_pause(self, frame, alarm):
        return alarm and self.method in ("pause", "regrasp")

    def resume_is_settled(self, settled, position):
        return settled

    def select_regrasp_joints(self):
        # Restore the recent strongest contacts, and recruit the thumb if it was absent.
        digits = tuple(ACTUATORS)
        supporters = np.argsort(-self.last_good, kind="stable")[:MIN_SUPPORTING_FINGERS]
        return tuple(dict.fromkeys([*(self.actuators[digits[i]] for i in supporters), self.actuator]))

    def paused_closure(self, elapsed):
        return min(FLEX_MAX, self.closure + FLEX_GAIN_PER_STEP)

    def drive_proposal(self, yaw):
        return next_drive_value(self.drive, self.drive_value, yaw)

    def __call__(self, tactile, action):
        frame = len(self.modes)
        palm = self.data.xquat[self.palm]
        cube = self.data.xquat[self.cube]
        position = self.data.xmat[self.palm].reshape(3, 3).T @ (self.data.xpos[self.cube] - self.data.xpos[self.palm])
        speed = float(np.linalg.norm(position - self.previous_position) / self.dt) if frame else np.nan
        self.previous_position = position
        if frame == PULSE_START_STEP:
            self.ref = PalmYaw(palm, cube)
        yaw = self.ref(palm, cube) if self.ref is not None else np.nan
        peaks = np.array([tactile[group].max() for group in self.groups])
        count = np.count_nonzero(peaks >= SUPPORT_THRESHOLD_N)
        settled = count >= MIN_SUPPORTING_FINGERS and speed <= RECOVERY_SPEED_M_S
        self.support_streak = self.support_streak + 1 if settled else 0
        if self.support_streak >= STABLE_SAMPLES:
            self.armed = True
            self.last_good = peaks
        risk = speed >= SPEED_HIGH_M_S or (count < MIN_SUPPORTING_FINGERS and speed >= SPEED_WHEN_WEAK_M_S)
        self.risk_streak = self.risk_streak + 1 if risk else 0
        gate = self.armed and frame >= PULSE_START_STEP + STABLE_SAMPLES and not self.alerted
        score, alarm = self.alarm_decision(gate, speed, tactile, peaks, yaw, position)
        self.alerted = self.alerted or alarm

        mode = "warmup" if self.ref is None else "turn"
        if self.should_start_pause(frame, alarm):
            self.pause_frame = frame
            if self.method == "regrasp":
                self.regrasp_joints = self.select_regrasp_joints()
        paused = self.pause_frame is not None and self.resume_frame is None
        if paused:
            elapsed = frame - self.pause_frame
            ready = self.resume_is_settled(settled, position)
            self.resume_streak = self.resume_streak + 1 if ready else 0
            if elapsed >= self.pause_min_steps and self.resume_streak >= STABLE_SAMPLES:
                self.resume_frame = frame
                paused = False
            elif elapsed >= PAUSE_LIMIT and self.timeout_frame is None:
                self.timeout_frame = frame
            if paused:
                mode = "hold_after_timeout" if self.timeout_frame is not None else self.method
        if self.resume_frame is not None and frame - self.resume_frame < RESUME_BLEND_STEPS:
            mode = "resume"
        drive_scale = 1.0
        if self.regrasp_joints:
            if paused:
                self.closure = self.paused_closure(elapsed)
            else:
                drive_scale, self.closure, mode = self.resume_controls(frame, settled, mode)

        if self.method != "baseline" and self.ref is not None:
            proposed = self.drive_proposal(yaw)
            joint = self.actuators[self.drive.digit]
            nominal = action.copy()
            nominal[joint] = np.clip(nominal[joint] + self.drive.sign * proposed, -1.0, 1.0)
            if not paused:
                self.drive_value = proposed if drive_scale == 1.0 else self.drive_value + drive_scale * (proposed - self.drive_value)
            action[joint] = np.clip(action[joint] + self.drive.sign * self.drive_value, -1.0, 1.0)
        else:
            nominal = action.copy()
        if self.regrasp_joints:
            indices = list(self.regrasp_joints)
            action[indices] = np.clip(action[indices] + self.closure, -1.0, 1.0)

        self.nominal.append(nominal)
        self.scores.append(score)
        self.gates.append(bool(gate))
        self.alarms.append(alarm)
        self.modes.append(mode)
        self.counts.append(count)
        self.yaws.append(yaw)
        self.speeds.append(speed)
        return action


def run_episode(env, seed, actions, method, drive, groups, actuators, start, pulse, *, controller=TurnController,
                reset_scene=None, pulse_profile_n=None):
    agent = controller(env.unwrapped, method, drive, groups, actuators)
    run = collect(env, seed, actions, pulse_force_n=pulse.strength, pulse_start_step=start,
                  pulse_direction=pulse.direction, pulse_steps=pulse.duration, policy=agent, measure_motion=True,
                  reset_scene=reset_scene, pulse_profile_n=pulse_profile_n)
    orient = run.motion
    ref = PalmYaw(orient.palm_quat[PULSE_START_STEP], orient.cube_quat[PULSE_START_STEP])
    yaw = np.array([ref(palm, cube) for palm, cube in zip(orient.palm_quat, orient.cube_quat)])
    np.testing.assert_allclose(yaw[PULSE_START_STEP:-1], agent.yaws[PULSE_START_STEP:], atol=1e-10, rtol=0)
    return run, agent, yaw


def log_episode(output, writer, seed, condition, method, start, pulse, episode, *, extra_signals=None):
    run, agent, yaw = episode
    forces = run.applied_force[:, None] * np.asarray(pulse.direction)
    extras = dict(zip(EXTRA_COLUMNS, (np.array([*agent.modes, "terminal"]), np.r_[agent.counts, np.nan],
                                     np.r_[agent.yaws, np.nan], np.r_[agent.speeds, np.nan],
                                     np.r_[forces[:, 1], np.nan], np.r_[forces[:, 2], np.nan])))
    if extra_signals:
        extras.update(extra_signals)
    row = write_trial(output, writer, seed, condition, method, start, run, agent, np.stack(agent.nominal),
                      yaw=yaw, extra_signals=extras, pulse_direction=pulse.direction)
    row.update(pulse_strength_n=pulse.strength, pulse_duration_steps=pulse.duration,
               pause_frame=agent.pause_frame, resume_frame=agent.resume_frame, timeout_frame=agent.timeout_frame,
               recovery_and_goal=row["recovered_by_deadline"] and row["goal_reached"])
    return row


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def calibrate(output, env, hold, scripted, groups, actuators):
    candidates = [Drive(digit, sign, gain) for digit in ACTUATORS for sign in (-1, 1) for gain in (.006, .014)]
    output.mkdir()
    (output / "traces").mkdir()
    angle_rows, pulse_rows = [], []
    with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS])
        writer.writeheader()
        for seed in DEV_SEEDS:
            episode = run_episode(env, seed, scripted, "baseline", None, groups, actuators, 26, CONTROL)
            angle_rows.append(log_episode(output, writer, seed, "angle", "baseline", 26, CONTROL, episode))
        angle_scores = []
        for index, drive in enumerate(candidates):
            name = f"feedback-{index:02}"
            rows = []
            for seed in DEV_SEEDS:
                episode = run_episode(env, seed, hold, "feedback", drive, groups, actuators, 26, CONTROL)
                rows.append(log_episode(output, writer, seed, "angle", name, 26, CONTROL, episode))
            angle_rows.extend(rows)
            angle_scores.append({"candidate": name, "drive": asdict(drive), "goal": sum(row["goal_reached"] for row in rows),
                                 "mean_error": float(np.mean([row["final_yaw_error_deg"] for row in rows]))})
        best = min(angle_scores, key=lambda score: (-score["goal"], score["mean_error"]))
        drive = Drive(**best["drive"])

        pulses = {"control": CONTROL, "lateral": LATERAL}
        pulse_scores = {}
        for case, direction in DIRECTIONS.items():
            options = []
            for strength, duration in PULSE_GRID:
                pulse = Pulse(direction, strength, duration)
                name = f"force-{strength:.1f}-steps-{duration}"
                rows = []
                for seed in DEV_SEEDS[:6]:
                    episode = run_episode(env, seed, hold, "feedback", drive, groups, actuators, 26, pulse)
                    rows.append(log_episode(output, writer, seed, f"cal-{case}", name, 26, pulse, episode))
                pulse_rows.extend(rows)
                options.append({"pulse": asdict(pulse), "drops": sum(row["dropped"] for row in rows),
                                "losses": sum(row["losses_after_pulse"] > 0 for row in rows)})
            # Target about one third drops in development, favoring trials with support losses.
            selected = min(options, key=lambda option: (abs(option["drops"] - 2), -option["losses"]))
            pulses[case] = Pulse(**selected["pulse"])
            pulse_scores[case] = options
    write_rows(output / "episodes.csv", angle_rows + pulse_rows)
    (output / "selection.json").write_text(json.dumps({
        "development_seeds": DEV_SEEDS, "angle_candidates": angle_scores, "selected_drive": best,
        "scripted_goal_successes": sum(row["goal_reached"] for row in angle_rows if row["method"] == "baseline"),
        "pulse_candidates": pulse_scores, "selected_pulses": {name: asdict(pulse) for name, pulse in pulses.items()},
    }, indent=2) + "\n", encoding="utf-8")
    return drive, pulses


def plot_example(output, rows, case=None):
    by_id = {(row["seed"], row["condition"], row["method"]): row for row in rows}
    treatments = [row for row in rows if row["method"] == "regrasp"
                  and (row["condition"] == case if case else row["condition"] != "control")]
    candidate = next((row for row in treatments if row["resume_frame"] is not None and row["recovery_and_goal"] and
                      not by_id[(row["seed"], row["condition"], "feedback")]["recovery_and_goal"]), None)
    if candidate is None:
        candidate = next((row for row in treatments if row["resume_frame"] is not None and row["recovered_by_deadline"]
                          and not by_id[(row["seed"], row["condition"], "feedback")]["recovered_by_deadline"]), None)
    if candidate is None:
        candidate = next((row for row in treatments if row["resume_frame"] is not None), treatments[0])
    seed, condition = candidate["seed"], candidate["condition"]
    fig = Figure(figsize=(9, 6), layout="constrained")
    titles = {"control": "sin pulso", "lateral": "pulso lateral", "upward": "pulso ascendente", "outward": "pulso oblicuo"}
    fig.suptitle(f"Pausa, agarre y reanudación · semilla {seed} · {titles[condition]}")
    support_ax, speed_ax, error_ax = fig.subplots(3, 1, sharex=True)
    styles = (("Maniobra anterior", "#65748a", "--"), ("Giro con consigna", "#273650", ":"),
              ("Solo pausa", "#9b6110", "-"), ("Pausa con reajuste", "#087a68", "-"))
    for method, (label, color, line) in zip(METHODS, styles):
        row = by_id[(seed, condition, method)]
        with np.load(output / row["trace"]) as data:
            frames = np.arange(len(data["time_s"]))
            support_ax.step(frames, data["supporting_fingers"], where="mid", label=label, color=color, linestyle=line)
            speed_ax.plot(frames, data["cube_relative_speed_m_s"], color=color, linestyle=line)
            error_ax.plot(frames, data["yaw_error_deg"], color=color, linestyle=line)
    start = candidate["pulse_start_action"]
    for axis in (support_ax, speed_ax, error_ax):
        if condition != "control":
            axis.axvspan(start, start + candidate["pulse_duration_steps"], color="#63778e", alpha=.22)
        if candidate["pause_frame"] is not None:
            axis.axvspan(candidate["pause_frame"], candidate["resume_frame"] or STEPS, color="#0d9b80", alpha=.12)
        axis.grid(alpha=.22)
    support_ax.legend(loc="upper right", ncol=2, fontsize=8)
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    support_ax.set_ylabel("Dedos en apoyo")
    speed_ax.set_ylabel("Vel. relativa\na la palma (m/s)")
    error_ax.set_ylabel("Error de giro (°)")
    error_ax.set_xlabel("Fotograma")
    path = f"example-{case}.png" if case else "example-by-frame.png"
    fig.savefig(output / path, dpi=150)
    return {**{key: candidate[key] for key in ("seed", "condition", "pause_frame", "resume_frame")}, "path": path}


def summarize_tests(output, rows, audit):
    report = write_summary(output, rows, policies=METHODS, conditions=CASES)
    for condition in CASES:
        feedback = {row["seed"]: row for row in rows if row["condition"] == condition and row["method"] == "feedback"}
        seeds = sorted(feedback)
        bootstrap = np.random.default_rng(5011).integers(0, len(seeds), size=(5000, len(seeds)))
        for method in METHODS:
            group = {row["seed"]: row for row in rows if row["condition"] == condition and row["method"] == method}
            metrics = report[condition]["methods"][method]
            metrics.update(
                paused=sum(row["pause_frame"] is not None for row in group.values()),
                resumed=sum(row["resume_frame"] is not None for row in group.values()),
                timed_out=sum(row["timeout_frame"] is not None for row in group.values()),
                joint_recovery_goal=sum(row["recovery_and_goal"] for row in group.values()),
            )
            paired = {}
            for key in ("recovered_by_deadline", "goal_reached", "dropped", "recovery_and_goal", "final_yaw_error_deg"):
                delta = np.array([float(group[s][key]) - float(feedback[s][key]) for s in seeds])
                paired[key] = {"delta": float(delta.mean()), "ci_95": np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist()}
            metrics["paired_vs_feedback"] = paired
    report["audit"] = {**audit, "illustrative_episode": plot_example(output, rows),
                       "examples_by_case": {case: plot_example(output, rows, case) for case in CASES}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/pause-regrasp-v2"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "traces").mkdir()
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    rows, exclusions = [], []
    replay_checks = 0
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        scripted = finger_maneuver(raw.model, hold)
        drive, pulses = calibrate(args.output / "calibration", env, hold, scripted, groups, actuators)
        print(f"Frozen feedback controller and pulses: {drive}, {pulses}", flush=True)
        protocol = {"environment": ENV_ID, "evaluation_seeds": TEST_SEEDS, "development_seeds": DEV_SEEDS,
                    "drive": asdict(drive), "cases": {name: asdict(pulse) for name, pulse in pulses.items()},
                    "pulse_start_action_range": [22, 30], "steps": STEPS, "target_palm_relative_yaw_deg": TARGET_DEG,
                    "risk_frames": RISK_FRAMES, "risk_speed_weak_m_s": SPEED_WHEN_WEAK_M_S, "risk_speed_high_m_s": SPEED_HIGH_M_S,
                    "pause_min_steps": PAUSE_MIN, "pause_timeout_steps": PAUSE_LIMIT,
                    "regrasp_max_per_joint": FLEX_MAX, "regrasp_increment_per_step": FLEX_GAIN_PER_STEP,
                    "resume_blend_steps": RESUME_BLEND_STEPS, "methods": METHODS,
                    "versions": {name: version(name) for name in ("mujoco", "numpy", "gymnasium-robotics")}}
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        with gzip.open(args.output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS])
            writer.writeheader()
            for seed in TEST_SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([seed, 6]))
                start = int(rng.integers(22, 31))
                base_feedback = run_episode(env, seed, hold, "feedback", drive, groups, actuators, start, CONTROL)
                support = support_events(base_feedback[0].contact_forces)[0][start - STABLE_SAMPLES + 1:start + 1]
                if len(support) != STABLE_SAMPLES or np.any(support < MIN_SUPPORTING_FINGERS):
                    exclusions.append({"seed": seed, "pulse_start_action": start, "support_counts": support.tolist()})
                    continue
                verify = not rows
                for case, pulse in pulses.items():
                    for method in METHODS:
                        nominal = scripted if method == "baseline" else hold
                        if case == "control" and method == "feedback":
                            episode = base_feedback
                        else:
                            episode = run_episode(env, seed, nominal, method, drive, groups, actuators, start, pulse)
                        run, agent, _ = episode
                        if method == "feedback":
                            feedback = run
                            assert_shared_prefix(base_feedback[0], run, start)
                        if method in ("pause", "regrasp"):
                            changed = np.flatnonzero(np.any(run.actions != feedback.actions, axis=1))
                            assert_shared_prefix(feedback, run, int(changed[0]) if changed.size else len(run.actions))
                        if verify:
                            replay, repeat_agent, _ = run_episode(env, seed, nominal, method, drive, groups, actuators, start, pulse)
                            assert_replay(run, replay)
                            np.testing.assert_array_equal(agent.modes, repeat_agent.modes)
                            replay_checks += 1
                        rows.append(log_episode(args.output, writer, seed, case, method, start, pulse, episode))
    finally:
        env.close()
    summarize_tests(args.output, rows, {"excluded": exclusions, "deterministic_replays": replay_checks})
    print(f"Completed {len(rows)} paired trials with {replay_checks} deterministic replay checks.")


if __name__ == "__main__":
    main()
