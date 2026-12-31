"""Evaluate a one-shot thumb correction triggered by the tactile observation."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from record_rollout import (
    ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_FORCE_N, PULSE_START_STEP, STABLE_SAMPLES,
    TOUCH_CHANNELS, assert_replay, assert_shared_prefix, collect, save_run, support_events,
)
from run_pilot import STEPS, finger_maneuver


TUNING_SEED = 42
NEW_SEEDS = tuple(range(48, 56))
THUMB_ACTUATOR = "robot0:A_THJ3"
ARM_N = 0.05
TRIGGER_N = 0.02
CORRECTION = 0.25
CORRECTION_STEPS = 3


class ThumbCorrection:
    def __init__(self, channels, actuator):
        self.channels = channels
        self.actuator = actuator
        self.stable_samples = 0
        self.steps_left = 0
        self.fired = False

    def __call__(self, tactile, action):
        peak = tactile[self.channels].max()
        if not self.fired and self.stable_samples >= STABLE_SAMPLES and peak < TRIGGER_N:
            self.steps_left = CORRECTION_STEPS
            self.fired = True
        self.stable_samples = self.stable_samples + 1 if peak >= ARM_N else 0
        if self.steps_left:
            action[self.actuator] = np.clip(action[self.actuator] + CORRECTION, -1.0, 1.0)
            self.steps_left -= 1
        return action


def yaw_change(rollout, reference_frame=PULSE_START_STEP):
    inverse = np.empty(4)
    relative = np.empty(4)
    mujoco.mju_negQuat(inverse, rollout.poses[reference_frame, 3:])
    yaw = []
    for quat in rollout.poses[:, 3:]:
        mujoco.mju_mulQuat(relative, quat, inverse)
        w, x, y, z = relative
        yaw.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.degrees(np.unwrap(yaw))


def summarize(seed, task, pulse, policy, run, base_actions):
    count, loss = support_events(run.contact_forces)
    changes = np.flatnonzero(np.any(run.actions != base_actions[: len(run.actions)], axis=1))
    post = slice(PULSE_START_STEP + 1, None)
    yaw = yaw_change(run)[post]
    return {
        "seed": seed,
        "seed_group": "tuning" if seed == TUNING_SEED else "new",
        "task": task,
        "pulse_n": pulse,
        "policy": policy,
        "correction_action_steps": " ".join(map(str, changes)),
        "low_support_frames": int(np.count_nonzero(count[post] < MIN_SUPPORTING_FINGERS)),
        "loss_onset_frames": " ".join(map(str, np.flatnonzero(loss & (np.arange(len(loss)) > PULSE_START_STEP)))),
        "peak_abs_yaw_change_deg": round(float(np.max(np.abs(yaw))), 3),
        "final_yaw_change_deg": round(float(yaw[-1]), 3),
    }


def plot_pair(path, task, baseline, reactive, channels, steps):
    fig = Figure(figsize=(9, 6), layout="constrained")
    titles = {"hold": "Agarre fijo", "turn": "Maniobra de giro"}
    fig.suptitle(f"Corrección táctil del pulgar · {titles[task]} · semilla {TUNING_SEED}")
    touch_ax, support_ax, yaw_ax = fig.subplots(3, 1, sharex=True)
    for run, label, color in ((baseline, "Sin corrección", "#283d5b"), (reactive, "Con corrección", "#087a68")):
        frames = np.arange(len(run.time))
        tactile = run.states[:, -TOUCH_CHANNELS:][:, channels].max(axis=1)
        touch_ax.plot(frames, tactile, label=label, color=color)
        support_ax.step(frames, support_events(run.contact_forces)[0], where="mid", label=label, color=color)
        yaw_ax.plot(frames, yaw_change(run), color=color)
    if steps.size:
        for axis in (touch_ax, support_ax, yaw_ax):
            axis.axvspan(steps[0], steps[-1] + 1, alpha=0.16, color="#c9790b", label="Corrección activa")
    touch_ax.axhline(TRIGGER_N, linestyle=":", color="0.5")
    support_ax.axhline(MIN_SUPPORTING_FINGERS, linestyle=":", color="0.5")
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    touch_ax.legend()
    touch_ax.set_ylabel("Pico táctil del pulgar (N)")
    support_ax.set_ylabel("Dedos en apoyo")
    yaw_ax.set_ylabel("Cambio de giro en Z (°)")
    yaw_ax.set_xlabel("Fotograma")
    for axis in (touch_ax, support_ax, yaw_ax):
        axis.grid(alpha=0.2)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/reactive-v1"))
    parser.add_argument("--video", action="store_true", help="Render the two tuning-seed grasp clips.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")

    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID, render_mode="rgb_array" if args.video else None)
    rows, excluded = [], []
    try:
        raw = env.unwrapped
        actuator = raw.model.actuator(THUMB_ACTUATOR).id
        channels = [i for i, sensor in enumerate(raw._touch_sensor_id)
                    if raw.model.sensor(sensor).name.startswith("robot0:TS_th")]
        if len(channels) != 15:
            raise RuntimeError(f"Expected 15 thumb channels, found {len(channels)}")

        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        commands = {"hold": hold, "turn": finger_maneuver(raw.model, hold)}
        for seed in (TUNING_SEED, *NEW_SEEDS):
            warmup = collect(env, seed, hold[:PULSE_START_STEP])
            support = support_events(warmup.contact_forces)[0][-STABLE_SAMPLES:]
            if len(support) < STABLE_SAMPLES or np.any(support < MIN_SUPPORTING_FINGERS):
                excluded.append({"seed": seed, "pre_pulse_support": support.tolist()})
                continue
            for task, actions in commands.items():
                for pulse in (0.0, PULSE_FORCE_N):
                    render = args.video and seed == TUNING_SEED and task == "hold" and pulse > 0
                    baseline = collect(env, seed, actions, pulse_force_n=pulse, render=render)
                    reactive = collect(env, seed, actions, pulse_force_n=pulse, render=render,
                                       policy=ThumbCorrection(channels, actuator))
                    assert_replay(baseline, collect(env, seed, actions, pulse_force_n=pulse))
                    assert_replay(reactive, collect(env, seed, actions, pulse_force_n=pulse,
                                                   policy=ThumbCorrection(channels, actuator)))
                    modified = np.flatnonzero(np.any(reactive.actions != baseline.actions, axis=1))
                    end_of_shared_prefix = int(modified[0]) if modified.size else len(baseline.actions)
                    assert_shared_prefix(baseline, reactive, end_of_shared_prefix)
                    for policy, rollout in (("baseline", baseline), ("reactive", reactive)):
                        row = summarize(seed, task, pulse, policy, rollout, actions)
                        folder = args.output / f"seed-{seed}-{task}-{pulse:.1f}N" / policy
                        save_run(folder, seed, rollout)
                        row["samples_path"] = str((folder / "samples.csv").relative_to(args.output))
                        rows.append(row)
                    if seed == TUNING_SEED and pulse > 0:
                        plot_pair(args.output / f"comparison-{task}.png", task, baseline, reactive, channels, modified)
    finally:
        env.close()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    config = {
        "tuning_seed": TUNING_SEED,
        "candidate_new_seeds": NEW_SEEDS,
        "excluded_by_stable_support_before_pulse": excluded,
        "actuator": THUMB_ACTUATOR,
        "thumb_channels_in_tactile_vector": channels,
        "arm_threshold_n": ARM_N,
        "trigger_threshold_n": TRIGGER_N,
        "arm_samples": STABLE_SAMPLES,
        "action_increment": CORRECTION,
        "action_steps": CORRECTION_STEPS,
        "yaw_metric": "World-frame relative yaw from the pre-pulse pose; not target tracking.",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} rollouts. Excluded {len(excluded)} seeds. Results in {args.output.resolve()}")


if __name__ == "__main__":
    main()
