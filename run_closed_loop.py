"""Compare tactile triggers for the same thumb correction on paired trials."""

import argparse
import csv
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch import nn

from collect_offline import PULSE_MAGNITUDES_N, STEPS, sensor_groups
from record_rollout import (
    CONTACT_GROUPS, CONTACT_POINT_MIN_FORCE_N, ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_START_STEP,
    PULSE_STEPS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS, assert_replay,
    assert_shared_prefix, collect, support_events,
)
from run_pilot import finger_maneuver
from run_reactive import ARM_N, CORRECTION, CORRECTION_STEPS, THUMB_ACTUATOR, TRIGGER_N, yaw_change
from train_offline import HISTORY, HORIZON


POLICIES = ("baseline", "pulgar", "persistencia", "mlp_1")
SEEDS = tuple(range(320, 416))
TARGET_DEG = 5.0
TARGET_TOLERANCE_DEG = 3.0
RECOVERY_STEPS = 12
RECOVERY_SPEED_M_S = 0.05
DROP_DEPTH_M = 0.035
BOOTSTRAP_SEED = 80176
BOOTSTRAP_REPS = 5000
FRAME_COLUMNS = (
    "seed", "condition", "method", "frame", "time_s", "supporting_fingers", "support_loss_onset",
    "cube_relative_speed_m_s", "stable_grasp", "drop_started", "has_dropped", "yaw_deg", "yaw_error_deg",
    "height_above_palm_m", "applied_x_n", "trigger_score", "eligible_gate", "alarm", "thumb_action_delta",
    *(f"{group}_force_n" for group in CONTACT_GROUPS),
    *(f"{group}_tangential_m_s" for group in CONTACT_GROUPS if group != "pa"),
)


class FrozenMLP:
    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["history"] != 1 or state["horizon"] != HORIZON:
            raise ValueError("The closed-loop trial requires the one-frame offline checkpoint")
        self.net = nn.Sequential(nn.Linear(TOUCH_CHANNELS, 48), nn.ReLU(), nn.Linear(48, 1))
        self.net.load_state_dict(state["state_dict"])
        self.net.eval()
        self.center = state["center"]
        self.scale = state["scale"]

    @torch.no_grad()
    def __call__(self, tactile):
        reading = torch.as_tensor(np.log1p(tactile), dtype=torch.float32)
        return float(self.net((reading - self.center) / self.scale).sigmoid().item())


class Trigger:
    def __init__(self, method, groups, actuator, mlp, thresholds):
        self.method, self.actuator, self.mlp = method, actuator, mlp
        self.groups = [groups[group] for group in CONTACT_GROUPS if group != "pa"]
        self.thumb = groups["th"]
        self.threshold = thresholds.get(method, np.inf)
        self.thumb_stable = self.grasp_stable = self.active = 0
        self.fired = False
        self.scores, self.gates, self.alarms = [], [], []

    def __call__(self, tactile, action):
        peaks = np.array([tactile[channels].max() for channels in self.groups])
        second = np.partition(peaks, -MIN_SUPPORTING_FINGERS)[-MIN_SUPPORTING_FINGERS]
        thumb = tactile[self.thumb].max()
        gate = len(self.scores) >= HISTORY - 1 and self.grasp_stable >= STABLE_SAMPLES
        if self.method == "persistencia":
            score = SUPPORT_THRESHOLD_N - second
        elif self.method == "mlp_1":
            score = self.mlp(tactile)
        elif self.method == "pulgar":
            score = float(self.thumb_stable >= STABLE_SAMPLES and thumb < TRIGGER_N)
        else:
            score = np.nan

        alarm = bool(gate and not self.fired and score >= self.threshold)
        if alarm:
            self.fired = True
            self.active = CORRECTION_STEPS
        if self.active:
            action[self.actuator] = np.clip(action[self.actuator] + CORRECTION, -1.0, 1.0)
            self.active -= 1
        self.scores.append(score)
        self.gates.append(gate)
        self.alarms.append(alarm)
        self.thumb_stable = self.thumb_stable + 1 if thumb >= ARM_N else 0
        self.grasp_stable = self.grasp_stable + 1 if second >= SUPPORT_THRESHOLD_N else 0
        return action


def sustained_starts(mask):
    """Return the first frame of each true sequence lasting at least three samples."""
    changes = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    lengths = np.flatnonzero(changes == -1) - starts
    return starts[lengths >= STABLE_SAMPLES]


def compute_outcomes(run, start, *, yaw=None):
    count, losses = support_events(run.contact_forces)
    if yaw is None:
        yaw = yaw_change(run, reference_frame=PULSE_START_STEP)
    yaw_error = np.abs((yaw - TARGET_DEG + 180) % 360 - 180)
    low = count < MIN_SUPPORTING_FINGERS
    relative_speed = np.r_[np.nan, np.linalg.norm(np.diff(run.motion.cube_in_palm_m, axis=0), axis=1) / np.diff(run.time)]
    stable = ~low & (relative_speed <= RECOVERY_SPEED_M_S)
    drops = sustained_starts(run.motion.cube_above_palm_m <= -DROP_DEPTH_M)
    post_losses = np.flatnonzero(losses & (np.arange(len(losses)) > start))
    deadline = start + RECOVERY_STEPS
    if deadline >= len(run.time):
        raise RuntimeError("The trial ended before the recovery deadline")
    first_recovery = None
    if post_losses.size:
        first_loss = int(post_losses[0])
        recovery_end_frames = sustained_starts(stable) + STABLE_SAMPLES - 1
        valid = recovery_end_frames[recovery_end_frames > first_loss]
        if valid.size and not np.any(drops <= valid[0]):
            first_recovery = int(valid[0])
    dropped = np.zeros(len(yaw), dtype=bool)
    if drops.size:
        dropped[drops[0]:] = True
    metrics = {
        "recovered_by_deadline": bool(stable[deadline - STABLE_SAMPLES + 1:deadline + 1].all() and not dropped[deadline]),
        "first_recovery_confirmation_frame": first_recovery,
        "losses_after_pulse": int(len(post_losses)),
        "lost_by_deadline": bool(np.any(post_losses <= deadline)),
        "low_support_frames": int(low[start + 1:].sum()),
        "dropped": bool(drops.size),
        "first_drop_frame": int(drops[0]) if drops.size else None,
        "goal_reached": bool(np.all(yaw_error[-STABLE_SAMPLES:] <= TARGET_TOLERANCE_DEG) and not drops.size),
        "final_yaw_deg": float(yaw[-1]),
        "final_yaw_error_deg": float(yaw_error[-1]),
    }
    signals = {
        "supporting_fingers": count, "support_loss_onset": losses, "cube_relative_speed_m_s": relative_speed,
        "stable_grasp": stable, "drop_started": np.isin(np.arange(len(yaw)), drops), "has_dropped": dropped,
        "yaw_deg": yaw, "yaw_error_deg": yaw_error,
    }
    return metrics, signals


def write_trial(output, writer, seed, condition, method, start, run, trigger, nominal, *, actuator_columns=None,
                yaw=None, extra_signals=None, pulse_direction=(1.0, 0.0, 0.0)):
    path = output / "traces" / f"{seed}-{condition}-{method}.npz"
    time, motion = run.time, run.motion
    metrics, signals = compute_outcomes(run, start, yaw=yaw)
    if extra_signals:
        signals.update(extra_signals)
    force_world = run.applied_force[:, None] * np.asarray(pulse_direction)
    alarm_frames = np.flatnonzero(trigger.alarms)
    action_delta = run.actions - nominal[:len(run.actions)]
    metrics.update({
        "first_alarm_frame": int(alarm_frames[0]) if alarm_frames.size else None,
        "correction_steps": int(np.count_nonzero(np.any(action_delta != 0, axis=1))),
        "corrected_before_or_at_pulse": bool(alarm_frames.size and alarm_frames[0] <= start),
    })
    for array in (trigger.scores, trigger.gates, trigger.alarms, run.applied_force):
        if len(array) != len(time) - 1:
            raise RuntimeError("A decision log must have one row per applied action")

    np.savez_compressed(path, time_s=time, observation=run.states, cube_pose=run.poses,
                        cube_position_palm_m=motion.cube_in_palm_m, height_above_palm_m=motion.cube_above_palm_m,
                        contact_force_n=run.contact_forces, finger_tangential_speed_m_s=motion.finger_tangential_speed_m_s,
                        executed_action=run.actions, nominal_action=nominal[:len(run.actions)], applied_x_n=force_world[:, 0],
                        applied_force_world_n=force_world, palm_quat=motion.palm_quat, cube_quat=motion.cube_quat,
                        trigger_score=trigger.scores, eligible_gate=trigger.gates, alarm=trigger.alarms, **signals)
    for frame, t in enumerate(time):
        row = {"seed": seed, "condition": condition, "method": method, "frame": frame, "time_s": f"{t:.3f}"}
        row.update({name: array[frame].item() for name, array in signals.items()})
        row["height_above_palm_m"] = motion.cube_above_palm_m[frame]
        for i, group in enumerate(CONTACT_GROUPS):
            row[f"{group}_force_n"] = run.contact_forces[frame, i]
            if group != "pa":
                row[f"{group}_tangential_m_s"] = motion.finger_tangential_speed_m_s[frame, i]
        if frame < len(run.actions):
            row.update(applied_x_n=force_world[frame, 0], trigger_score=trigger.scores[frame],
                       eligible_gate=trigger.gates[frame], alarm=trigger.alarms[frame],
                       thumb_action_delta=action_delta[frame, trigger.actuator])
            if actuator_columns:
                row.update({name: action_delta[frame, index] for name, index in actuator_columns.items()})
        writer.writerow(row)
    return {"seed": seed, "condition": condition, "method": method, "pulse_start_action": start,
            "pulse_x_n": float(force_world[start, 0]), "trace": str(path.relative_to(output)), **metrics}


def write_summary(output, rows, *, policies=POLICIES, conditions=("pulse", "control")):
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for condition in conditions:
        pairs = {method: {row["seed"]: row for row in rows if row["condition"] == condition and row["method"] == method}
                 for method in policies}
        seeds = sorted(pairs["baseline"])
        if any(set(table) != set(seeds) for table in pairs.values()):
            raise RuntimeError("The evaluation arms do not have the same seed set")
        selected = [seed for seed in seeds if pairs["baseline"][seed]["lost_by_deadline"]]
        sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))
        summary[condition] = {"episodes_per_method": len(seeds), "baseline_lost_by_deadline": len(selected), "methods": {}}
        for method, table in pairs.items():
            episodes = [table[seed] for seed in seeds]
            means, intervals = {}, {}
            for name in ("recovered_by_deadline", "dropped", "goal_reached", "final_yaw_error_deg", "low_support_frames"):
                values = np.array([row[name] for row in episodes], dtype=float)
                baseline = np.array([pairs["baseline"][seed][name] for seed in seeds], dtype=float)
                diff = values - baseline
                means[name] = float(values.mean())
                intervals[name] = {"mean_delta": float(diff.mean()),
                                   "ci_95": np.quantile(diff[sampled].mean(axis=1), [.025, .975]).tolist()}
            summary[condition]["methods"][method] = {
                **means, "paired_vs_baseline": intervals,
                "recovered_in_baseline_loss_subset": sum(table[seed]["recovered_by_deadline"] for seed in selected),
                "triggered": sum(row["first_alarm_frame"] is not None for row in episodes),
                "triggered_before_or_at_pulse": sum(row["corrected_before_or_at_pulse"] for row in episodes),
                "losses": sum(row["losses_after_pulse"] for row in episodes),
            }
    return summary


def plot_example(output, rows):
    pulsed = [row for row in rows if row["condition"] == "pulse"]
    mlp_triggers = {row["seed"] for row in pulsed if row["method"] == "mlp_1" and row["first_alarm_frame"] is not None}
    candidates = [row for row in pulsed if row["method"] == "baseline" and row["lost_by_deadline"]]
    primary = next((row for row in candidates if row["seed"] in mlp_triggers), (candidates or pulsed)[0])
    seed, start = primary["seed"], primary["pulse_start_action"]
    fig = Figure(figsize=(9, 6), layout="constrained")
    fig.suptitle(f"Comparación por fotograma · semilla {seed} · pulso {primary['pulse_x_n']:+.2f} N")
    support_ax, speed_ax, error_ax = fig.subplots(3, 1, sharex=True)
    labels = ("Sin corrección", "Pulgar", "Persistencia", "MLP de 1 fotograma")
    colors = ("#374151", "#b45309", "#087a68", "#9c407d")
    case = {row["method"]: row for row in pulsed if row["seed"] == seed}
    for method, label, color in zip(POLICIES, labels, colors):
        row = case[method]
        with np.load(output / row["trace"]) as data:
            frames = np.arange(len(data["time_s"]))
            support_ax.step(frames, data["supporting_fingers"], where="mid", label=label, color=color)
            contacts = data["finger_tangential_speed_m_s"]
            peak = np.max(np.where(np.isnan(contacts), -np.inf, contacts), axis=1)
            peak[~np.isfinite(peak)] = np.nan
            speed_ax.plot(frames, peak, color=color)
            error_ax.plot(frames, data["yaw_error_deg"], color=color)
            alarm = row["first_alarm_frame"]
            if alarm is not None:
                support_ax.scatter(alarm, data["supporting_fingers"][alarm], color=color, marker="D", s=34, zorder=5)
    support_ax.legend(fontsize=8, loc="upper right", ncol=2)
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    support_ax.set_ylabel("Dedos en apoyo")
    speed_ax.set_ylabel("Vel. tangencial\nmáx. (m/s)")
    error_ax.set_ylabel("Error de giro (°)")
    error_ax.set_xlabel("Fotograma")
    for axis in (support_ax, speed_ax, error_ax):
        axis.axvspan(start, start + PULSE_STEPS, color="#9ca3af", alpha=.22)
        axis.axvline(start + RECOVERY_STEPS, color=".5", linestyle=":")
        axis.grid(alpha=.16)
    fig.savefig(output / "example-by-frame.png", dpi=150)
    return seed


def run_episode(env, seed, commands, method, groups, actuator, mlp, thresholds, start, pulse):
    trigger = Trigger(method, groups, actuator, mlp, thresholds)
    rollout = collect(env, seed, commands, pulse_force_n=pulse, pulse_start_step=start, policy=trigger, measure_motion=True)
    return rollout, trigger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, default=Path("runs/offline-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/closed-loop-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    torch.set_num_threads(1)
    report = json.loads((args.offline / "metrics.json").read_text(encoding="utf-8"))
    threshold = {item["model"]: item["threshold"] for item in report["results"] if item["model"] in POLICIES}
    model_path = args.offline / "mlp_1.pt"
    mlp = FrozenMLP(model_path)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "traces").mkdir()
    config = {
        "environment": ENV_ID, "seeds": SEEDS, "steps": STEPS, "pulse_start_actions": [11, 31],
        "magnitudes_n": PULSE_MAGNITUDES_N, "directions": [-1, 1], "pulse_duration_steps": PULSE_STEPS,
        "target_deg": TARGET_DEG, "reference_frame": PULSE_START_STEP, "target_tolerance_deg": TARGET_TOLERANCE_DEG,
        "recovery_deadline_steps": RECOVERY_STEPS, "recovery_speed_m_s": RECOVERY_SPEED_M_S,
        "drop_depth_below_palm_m": DROP_DEPTH_M, "consecutive_frames": STABLE_SAMPLES,
        "tangential_contact_force_min_n": CONTACT_POINT_MIN_FORCE_N, "support_min_force_n": SUPPORT_THRESHOLD_N,
        "mlp_checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(), "thresholds": threshold,
        "trigger_first_frame": HISTORY - 1, "actuator": THUMB_ACTUATOR, "correction_delta": CORRECTION,
        "correction_steps": CORRECTION_STEPS, "versions": {name: version(name) for name in ("gymnasium-robotics", "mujoco", "numpy", "torch")},
        "frame_convention": "Observations at t; input force, alarm and actuator command apply on t→t+1. NaN tangential speed means no contact over threshold.",
    }
    (args.output / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    rows, exclusions = [], []
    replay_checks = 0
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuator = raw.model.actuator(THUMB_ACTUATOR).id
        nominal = finger_maneuver(raw.model, np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype))
        with gzip.open(args.output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FRAME_COLUMNS)
            writer.writeheader()
            for seed in SEEDS:
                rng = np.random.default_rng(np.random.SeedSequence([seed, 4]))
                start = int(rng.integers(11, 32))
                pulse = float(rng.choice(PULSE_MAGNITUDES_N) * rng.choice((-1, 1)))
                base, base_trigger = run_episode(env, seed, nominal, "baseline", groups, actuator, mlp, threshold, start, 0.0)
                before = support_events(base.contact_forces)[0][start - STABLE_SAMPLES + 1:start + 1]
                if len(before) != STABLE_SAMPLES or np.any(before < MIN_SUPPORTING_FINGERS):
                    exclusions.append({"seed": seed, "pulse_start_action": start, "pulse_x_n": pulse, "support_counts": before.tolist()})
                    continue

                verify_replays = not rows
                for condition, force in (("control", 0.0), ("pulse", pulse)):
                    control = base
                    for method in POLICIES:
                        if method == "baseline" and condition == "control":
                            run, trigger = base, base_trigger
                        else:
                            run, trigger = run_episode(env, seed, nominal, method, groups, actuator, mlp, threshold, start, force)
                        if method == "baseline":
                            control = run
                            assert_shared_prefix(base, run, start)
                        else:
                            changes = np.flatnonzero(np.any(run.actions != control.actions, axis=1))
                            end = int(changes[0]) if changes.size else len(run.actions)
                            assert_shared_prefix(control, run, end)
                        if verify_replays:
                            repeat, repeat_trigger = run_episode(env, seed, nominal, method, groups, actuator, mlp, threshold, start, force)
                            assert_replay(run, repeat)
                            np.testing.assert_array_equal(trigger.scores, repeat_trigger.scores)
                            np.testing.assert_array_equal(trigger.alarms, repeat_trigger.alarms)
                            replay_checks += 1
                        rows.append(write_trial(args.output, writer, seed, condition, method, start, run, trigger, nominal))
    finally:
        env.close()

    summary = write_summary(args.output, rows)
    summary["audit"] = {"seed_exclusions": exclusions, "replay_checks": replay_checks,
                        "example_seed": plot_example(args.output, rows)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(rows)} trials on {summary['pulse']['episodes_per_method']} eligible seeds; {replay_checks} deterministic replay checks.")


if __name__ == "__main__":
    main()
