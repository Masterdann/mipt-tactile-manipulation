"""Compare a common tactile alarm with three thumb or finger interventions."""

import argparse
import csv
import gzip
import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from collect_offline import PULSE_MAGNITUDES_N, STEPS, sensor_groups
from record_rollout import (
    CONTACT_GROUPS, ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_STEPS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N,
    assert_replay, assert_shared_prefix, collect, support_events,
)
from run_closed_loop import FRAME_COLUMNS, write_summary, write_trial
from run_pilot import finger_maneuver
from run_reactive import CORRECTION, CORRECTION_STEPS, THUMB_ACTUATOR
from train_offline import HISTORY


METHODS = ("baseline", "thumb", "selective", "shared")
CONDITIONS = ("control", "pulse", "strong")
SEEDS = tuple(range(500, 572))
STRONG_N = (1.5, 2.0, 2.5)
MIN_DELTA_N = .04
MAX_REMAINING_FRACTION = .5
ACTUATORS = {"th": THUMB_ACTUATOR, "ff": "robot0:A_FFJ2", "mf": "robot0:A_MFJ2",
             "rf": "robot0:A_RFJ2", "lf": "robot0:A_LFJ2"}


class SelectiveCorrection:
    def __init__(self, method, channel_groups, actuators):
        self.method = method
        self.groups = [channel_groups[key] for key in ACTUATORS]
        self.actuators = list(actuators.values())
        self.actuator = actuators["th"]  # The shared trace writer logs the thumb command for every method.
        self.peaks, self.scores, self.gates, self.alarms = [], [], [], []
        self.target = self.anchor = None
        self.active = 0
        self.adjustments = ()

    def __call__(self, tactile, action):
        peaks = np.array([tactile[indices].max() for indices in self.groups])
        gate, score, alarm = False, np.nan, False
        if len(self.peaks) >= HISTORY - 1:
            prior = np.stack(self.peaks[-STABLE_SAMPLES:])
            gate = bool(np.all(np.count_nonzero(prior >= SUPPORT_THRESHOLD_N, axis=1) >= MIN_SUPPORTING_FINGERS))
            stable = prior.min(axis=0)
            drop = stable - peaks
            candidates = (stable >= SUPPORT_THRESHOLD_N) & (peaks <= stable * MAX_REMAINING_FRACTION)
            score = float(np.max(np.where(candidates, drop, 0)))
            alarm = gate and self.target is None and score >= MIN_DELTA_N
            if alarm:
                self.target = int(np.argmax(np.where(candidates, drop, -np.inf)))
                remaining = peaks.copy()
                remaining[self.target] = -np.inf
                self.anchor = int(np.argmax(remaining))
                selected = self.actuators[self.target]
                if self.method == "thumb":
                    self.adjustments = ((self.actuator, CORRECTION),)
                elif self.method == "selective":
                    self.adjustments = ((selected, CORRECTION),)
                elif self.method == "shared":
                    self.adjustments = ((selected, CORRECTION / 2), (self.actuators[self.anchor], CORRECTION / 2))
                self.active = CORRECTION_STEPS
        if self.active:
            for joint, delta in self.adjustments:
                action[joint] = np.clip(action[joint] + delta, -1.0, 1.0)
            self.active -= 1
        self.peaks.append(peaks)
        self.scores.append(score)
        self.gates.append(gate)
        self.alarms.append(alarm)
        return action


def run_episode(env, seed, nominal, method, groups, actuators, start, force):
    policy = SelectiveCorrection(method, groups, actuators)
    run = collect(env, seed, nominal, pulse_start_step=start, pulse_force_n=force, policy=policy, measure_motion=True)
    return run, policy


def plot_example(output, rows):
    pulsed = [row for row in rows if row["condition"] in ("strong", "pulse")]
    baseline = {(row["seed"], row["condition"]): row for row in pulsed if row["method"] == "baseline"}
    candidate = next((row for row in pulsed if row["method"] == "selective" and row["recovered_by_deadline"]
                      and not baseline[(row["seed"], row["condition"])]["recovered_by_deadline"]), None)
    if candidate is None:
        candidate = next((row for row in pulsed if row["method"] == "selective" and row["correction_steps"]), pulsed[0])
    seed, condition = candidate["seed"], candidate["condition"]
    subset = {row["method"]: row for row in pulsed if row["seed"] == seed and row["condition"] == condition}
    fig = Figure(figsize=(8, 5), layout="constrained")
    fig.suptitle(f"Recuperación dirigida por dedo · semilla {seed} · pulso {candidate['pulse_x_n']:+.2f} N")
    support_ax, error_ax = fig.subplots(2, 1, sharex=True)
    styles = (("Sin corrección", "#374151", "--"), ("Pulgar fijo", "#a84f0d", "-"),
              ("Dedo descargado", "#087a68", "-"), ("Ajuste repartido", "#963f74", "-."))
    for method, (label, color, line) in zip(METHODS, styles):
        row = subset[method]
        with np.load(output / row["trace"]) as data:
            frames = np.arange(len(data["time_s"]))
            support_ax.step(frames, data["supporting_fingers"], where="mid", label=label, color=color, linestyle=line)
            error_ax.plot(frames, data["yaw_error_deg"], color=color, linestyle=line)
    frame = candidate["first_alarm_frame"]
    start = candidate["pulse_start_action"]
    for axis in (support_ax, error_ax):
        axis.axvspan(start, start + PULSE_STEPS, color="#63778e", alpha=.15)
        if frame is not None:
            axis.axvline(frame, color=".4", linestyle=":")
        axis.grid(alpha=.22)
    support_ax.legend(loc="upper right", ncol=2, fontsize=8)
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    support_ax.set_ylabel("Dedos en apoyo")
    error_ax.set_ylabel("Error de giro (°)")
    error_ax.set_xlabel("Fotograma")
    fig.savefig(output / "example-by-frame.png", dpi=150)
    return {"seed": seed, "condition": condition, "alarm_frame": frame, "selected_digit": candidate["selected_digit"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/selective-recovery-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "traces").mkdir()
    protocol = {
        "environment": ENV_ID, "seeds": SEEDS, "steps": STEPS, "methods": METHODS, "actuators": ACTUATORS,
        "pulse_start_action_range": [11, 31], "pulse_duration_steps": PULSE_STEPS,
        "pulse_magnitudes_n": PULSE_MAGNITUDES_N, "strong_pulse_magnitudes_n": STRONG_N,
        "drop_fraction": 1 - MAX_REMAINING_FRACTION, "min_tactile_delta_n": MIN_DELTA_N,
        "correction_delta_total": CORRECTION, "correction_steps": CORRECTION_STEPS,
        "frame_convention": "The sensor sample at t decides commands for the transition from t to t+1.",
        "versions": {name: version(name) for name in ("gymnasium-robotics", "mujoco", "numpy")},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    rows, exclusions = [], []
    replay_checks = 0
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        delta_columns = {f"{group}_action_delta": index for group, index in actuators.items() if group != "th"}
        nominal = finger_maneuver(raw.model, np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype))
        with gzip.open(args.output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *delta_columns])
            writer.writeheader()
            for seed in SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
                start = int(rng.integers(11, 32))
                sign = int(rng.choice((-1, 1)))
                forces = (0.0, float(sign * rng.choice(PULSE_MAGNITUDES_N)), float(sign * rng.choice(STRONG_N)))
                control, control_detector = run_episode(env, seed, nominal, "baseline", groups, actuators, start, 0.0)
                before = support_events(control.contact_forces)[0][start - STABLE_SAMPLES + 1:start + 1]
                if len(before) != STABLE_SAMPLES or np.any(before < MIN_SUPPORTING_FINGERS):
                    exclusions.append({"seed": seed, "start": start, "support_counts": before.tolist()})
                    continue

                verify_replays = not rows
                for condition, force in zip(CONDITIONS, forces):
                    for method in METHODS:
                        if method == "baseline" and condition == "control":
                            run, detector = control, control_detector
                        else:
                            run, detector = run_episode(env, seed, nominal, method, groups, actuators, start, force)
                        if method == "baseline":
                            assert_shared_prefix(control, run, start)
                            base, base_detector = run, detector
                        else:
                            np.testing.assert_array_equal(detector.alarms, base_detector.alarms)
                            if detector.target != base_detector.target or detector.anchor != base_detector.anchor:
                                raise RuntimeError("The paired method chose a different alarm or target")
                            changes = np.flatnonzero(np.any(run.actions != base.actions, axis=1))
                            assert_shared_prefix(base, run, int(changes[0]) if changes.size else len(run.actions))
                        if verify_replays:
                            repeat, repeat_detector = run_episode(env, seed, nominal, method, groups, actuators, start, force)
                            assert_replay(run, repeat)
                            np.testing.assert_array_equal(detector.scores, repeat_detector.scores)
                            replay_checks += 1
                        row = write_trial(args.output, writer, seed, condition, method, start, run, detector, nominal,
                                          actuator_columns=delta_columns)
                        digits = tuple(ACTUATORS)
                        row["selected_digit"] = digits[detector.target] if detector.target is not None else None
                        row["anchor_digit"] = digits[detector.anchor] if detector.anchor is not None else None
                        rows.append(row)
    finally:
        env.close()

    report = write_summary(args.output, rows, policies=METHODS, conditions=CONDITIONS)
    report["audit"] = {"excluded": exclusions, "replayed": replay_checks, "example": plot_example(args.output, rows)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(rows)} trials on {report['pulse']['episodes_per_method']} eligible seeds; {replay_checks} deterministic replay checks.")


if __name__ == "__main__":
    main()
