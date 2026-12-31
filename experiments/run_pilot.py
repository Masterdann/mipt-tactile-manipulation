"""Check support-loss labels across matched rollouts and a finger maneuver."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from record_rollout import (
    ENV_ID,
    MIN_SUPPORTING_FINGERS,
    PULSE_FORCE_N,
    PULSE_START_STEP,
    SUPPORT_THRESHOLD_N,
    assert_replay,
    assert_shared_prefix,
    collect,
    save_run,
    support_events,
)


SEEDS = (42, 43, 44, 45, 46, 47)
PULSE_FORCES_N = (0.0, 0.1, 0.2, PULSE_FORCE_N)
THRESHOLDS_N = (0.03, SUPPORT_THRESHOLD_N, 0.08)
STEPS = 50
FINGER_SEED = 42
FINGER_ACTUATOR = "robot0:A_LFJ2"
FINGER_PEAK_COMMAND = 0.5
FINGER_COMMAND_STEPS = 20


def finger_maneuver(model, base_actions):
    actions = base_actions.copy()
    actuator = model.actuator(FINGER_ACTUATOR).id
    stop = PULSE_START_STEP + FINGER_COMMAND_STEPS
    actions[PULSE_START_STEP:stop, actuator] = FINGER_PEAK_COMMAND * np.sin(
        np.linspace(0, np.pi, FINGER_COMMAND_STEPS)
    )
    return actions


def summarize_episode(episode, seed, condition, force, rollout):
    counts, onsets = support_events(rollout.contact_forces)
    finger_supports = rollout.contact_forces[:, :-1] >= SUPPORT_THRESHOLD_N
    support_switches = np.any(finger_supports[1:] != finger_supports[:-1], axis=1)
    grip_retained = np.minimum(counts[1:], counts[:-1]) >= MIN_SUPPORTING_FINGERS
    switches = np.flatnonzero(support_switches & grip_retained) + 1
    event_frames = np.flatnonzero(onsets)
    rotation_error = np.empty(3)
    angle_change = []
    initial_quat = rollout.poses[PULSE_START_STEP, 3:]
    for quat in rollout.poses[PULSE_START_STEP:, 3:]:
        mujoco.mju_subQuat(rotation_error, quat, initial_quat)
        angle_change.append(np.degrees(np.linalg.norm(rotation_error)))
    return {
        "episode": episode,
        "seed": seed,
        "condition": condition,
        "pulse_n": force,
        "loss_frames": " ".join(map(str, event_frames)),
        "loss_before_or_at_start": int(np.count_nonzero(event_frames <= PULSE_START_STEP)),
        "loss_after_start": int(np.count_nonzero(event_frames > PULSE_START_STEP)),
        "supported_switch_frames_after_start": " ".join(map(str, switches[switches > PULSE_START_STEP])),
        "peak_cube_rotation_deg_after_start": round(float(max(angle_change)), 3),
        "samples_path": f"{episode}/samples.csv",
        "trajectory_path": f"{episode}/trajectory.npz",
        "gif_path": f"{episode}/rollout.gif" if rollout.frames else "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/pilot-v1"))
    parser.add_argument("--video", action="store_true", help="Render the mild-pulse and finger examples.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")

    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID, render_mode="rgb_array" if args.video else None)
    rows = []
    episode_forces = []
    try:
        base_actions = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        for seed in SEEDS:
            control = collect(env, seed, base_actions)
            for force in PULSE_FORCES_N:
                condition = "pulse" if force else "control"
                episode = f"seed-{seed}-{condition}-{force:.1f}N"
                make_video = args.video and seed == FINGER_SEED and force == 0.2
                rollout = collect(env, seed, base_actions, render=make_video, pulse_force_n=force)
                assert_shared_prefix(control, rollout, PULSE_START_STEP)
                assert_replay(rollout, collect(env, seed, base_actions, pulse_force_n=force))
                save_run(args.output / episode, seed, rollout)
                rows.append(summarize_episode(episode, seed, condition, force, rollout))
                episode_forces.append(rollout.contact_forces)

        maneuver = finger_maneuver(env.unwrapped.model, base_actions)
        rollout = collect(env, FINGER_SEED, maneuver, render=args.video)
        assert_replay(rollout, collect(env, FINGER_SEED, maneuver))
        assert_shared_prefix(collect(env, FINGER_SEED, base_actions), rollout, PULSE_START_STEP)
        episode = f"seed-{FINGER_SEED}-finger-maneuver"
        save_run(args.output / episode, FINGER_SEED, rollout)
        rows.append(summarize_episode(episode, FINGER_SEED, "finger_maneuver", 0.0, rollout))
        episode_forces.append(rollout.contact_forces)
    finally:
        env.close()

    with (args.output / "index.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    sensitivity = []
    for row, forces in zip(rows, episode_forces):
        frames_by_threshold = {}
        for threshold in THRESHOLDS_N:
            _, onsets = support_events(forces, threshold_n=threshold)
            frames_by_threshold[str(threshold)] = np.flatnonzero(onsets).tolist()
        if any(frames_by_threshold.values()):
            sensitivity.append({"episode": row["episode"], "loss_frames_by_threshold_n": frames_by_threshold})
    manifest = {
        "purpose": "Exploratory support-label check. The seeds and maneuvers include pilot-selected examples.",
        "seeds": SEEDS,
        "pulse_forces_n": PULSE_FORCES_N,
        "control_steps": STEPS,
        "start_frame": PULSE_START_STEP,
        "finger_maneuver": {
            "seed": FINGER_SEED,
            "actuator": FINGER_ACTUATOR,
            "peak_scale": FINGER_PEAK_COMMAND,
            "steps": FINGER_COMMAND_STEPS,
        },
        "thresholds_n": THRESHOLDS_N,
        "episodes_with_any_loss_under_sensitivity_check": sensitivity,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and indexed {len(rows)} episodes in {args.output.resolve()}")


if __name__ == "__main__":
    main()
