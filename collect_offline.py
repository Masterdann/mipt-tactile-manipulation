"""Collect matched Shadow Hand episodes and split by initial-state seed."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from record_rollout import (
    CONTACT_GROUPS, ENV_ID, LOSS_SAMPLES, MIN_SUPPORTING_FINGERS, PULSE_STEPS,
    STABLE_SAMPLES, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS, assert_shared_prefix, collect, support_events,
)
from run_pilot import finger_maneuver


STEPS = 60
SEED_START = 100
N_SEEDS = 144
SPLIT_SEED = 9107
PULSE_MAGNITUDES_N = (0.35, 0.55, 0.75, 0.95, 1.15)


def sensor_groups(raw):
    groups = {prefix: [] for prefix in CONTACT_GROUPS}
    for channel, sensor_id in enumerate(raw._touch_sensor_id):
        name = raw.model.sensor(sensor_id).name
        groups[name.removeprefix("robot0:TS_")[:2]].append(channel)
    if sorted(channel for channels in groups.values() for channel in channels) != list(range(TOUCH_CHANNELS)):
        raise RuntimeError("Wrong tactile channel mapping")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/offline-data-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")

    rng = np.random.default_rng(SPLIT_SEED)
    seeds = rng.permutation(np.arange(SEED_START, SEED_START + N_SEEDS))
    split_seeds = dict(zip(("train", "validation", "test"), np.split(seeds, [100, 122])))
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    records, excluded = [], []
    traces = {key: [] for key in ("time_s", "tactile", "cube_pose", "contact_force_n", "supporting_fingers", "loss_onset")}
    offset = 0
    try:
        groups = sensor_groups(env.unwrapped)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        commands = {"hold": hold, "turn": finger_maneuver(env.unwrapped.model, hold)}
        for split, group_seeds in split_seeds.items():
            for seed in sorted(map(int, group_seeds)):
                for task_index, (task, actions) in enumerate(commands.items()):
                    schedule = np.random.default_rng(np.random.SeedSequence([seed, task_index]))
                    start = int(schedule.integers(11, 32))
                    pulse = float(schedule.choice(PULSE_MAGNITUDES_N) * schedule.choice((-1, 1)))
                    control = collect(env, seed, actions)
                    support, _ = support_events(control.contact_forces)
                    before_pulse = support[start - STABLE_SAMPLES + 1:start + 1]
                    if len(before_pulse) < STABLE_SAMPLES or np.any(before_pulse < MIN_SUPPORTING_FINGERS):
                        excluded.append({"seed": seed, "split": split, "task": task, "start_frame": start})
                        continue

                    perturbed = collect(env, seed, actions, pulse_force_n=pulse, pulse_start_step=start)
                    assert_shared_prefix(control, perturbed, start)
                    for condition, force, run in (("control", 0.0, control), ("pulse", pulse, perturbed)):
                        count, onset = support_events(run.contact_forces)
                        length = len(run.time)
                        record = {
                            "id": len(records), "seed": seed, "split": split, "task": task, "condition": condition,
                            "pulse_x_n": force, "pair_start_frame": start, "offset": offset, "length": length,
                        }
                        records.append(record)
                        columns = (run.time, run.states[:, -TOUCH_CHANNELS:], run.poses, run.contact_forces, count, onset)
                        for trace, values in zip(traces.values(), columns):
                            trace.append(values)
                        offset += length
    finally:
        env.close()

    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "trajectories.npz", **{key: np.concatenate(parts) for key, parts in traces.items()})
    manifest = {
        "environment": ENV_ID,
        "versions": {name: version(name) for name in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")},
        "split_seeds": {split: sorted(map(int, group_seeds)) for split, group_seeds in split_seeds.items()},
        "split_rng_seed": SPLIT_SEED,
        "steps": STEPS,
        "pulse_duration_steps": PULSE_STEPS,
        "support_rule": {"threshold_n": SUPPORT_THRESHOLD_N, "min_fingers": MIN_SUPPORTING_FINGERS,
                         "stable_samples": STABLE_SAMPLES, "loss_samples": LOSS_SAMPLES},
        "sensor_groups": groups,
        "episodes": records,
        "excluded_pairs": excluded,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} episodes with {len(excluded)} excluded pairs to {args.output.resolve()}")


if __name__ == "__main__":
    main()
