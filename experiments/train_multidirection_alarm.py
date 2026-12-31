"""Retrain the touch alarm on ramps pushing in random directions, keeping some directions and shapes unseen.

collect: nominal trajectories with a control, a known upward ramp and three random pushes per seed and friction.
train:   same network, sensor noise and threshold rule as train_touch_alarm.py, compared offline with the previous alarm.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

from analyze_stable_support_frames import sensor_channels
from collect_gradual_feasibility import GRADUAL, linear_ramp
from record_rollout import STABLE_SAMPLES, TOUCH_CHANNELS
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, matched_reset, read_json, run_episode,
    sensor_groups, write_json,
)
from run_catch_resume_confirmation import falls_later
from run_closed_loop import compute_outcomes
from run_touch_loop_pilot import first
from run_yaw_dose import DoseController
from train_touch_alarm import (
    FALL_WEIGHT, NET_SEEDS, OnlineTouchAlarm, add_noise, fit, score_all, touch_features, touch_ready, wide_start,
)


TRAIN_SEEDS, VALIDATION_SEEDS = tuple(range(22000, 23024)), tuple(range(23024, 23280))
SLOTS = ("control", "known", "random_1", "random_2", "random_3")
THIRD, HALF = 3 ** -.5, 2 ** -.5
# Never used in training, nor any direction within RESERVED_CONE_DEG of them. Abrupt pushes and waves are also unseen shapes.
RESERVED = {"+x+y": (HALF, HALF, 0.), "-x+y": (-HALF, HALF, 0.), "+x+y+up": (THIRD, THIRD, THIRD), "-x+y+up": (-THIRD, THIRD, THIRD),
            "+x-y+up": (THIRD, -THIRD, THIRD), "-x-y+up": (-THIRD, -THIRD, THIRD)}
RESERVED_CONE_DEG = 20
SCALE, FRAMES = (.5, 1.75), (6, 25)


def training_force(seed, friction, slot):
    """Direction and force profile of one training trial."""
    if slot == "control":
        return tuple(DIRECTION), GRADUAL["control"]
    if slot == "known":
        return tuple(DIRECTION), GRADUAL[("ramp", "ramp20")[seed % 2]]
    rng = np.random.default_rng(np.random.SeedSequence([seed, round(100 * friction), SLOTS.index(slot), 47]))
    while True:
        direction = rng.standard_normal(3)
        direction /= np.linalg.norm(direction)
        if max(direction @ np.array(axis) for axis in RESERVED.values()) < np.cos(np.radians(RESERVED_CONE_DEG)):
            break
    scale = rng.uniform(*SCALE)
    return tuple(direction.tolist()), tuple(scale * value for value in linear_ramp(int(rng.integers(*FRAMES))))


def slot_noise(seed, friction, slot):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), round(100 * float(friction)), 500 + SLOTS.index(str(slot)), 31]))
    return rng.standard_normal((2, STEPS, TOUCH_CHANNELS), dtype=np.float32)


def collect_block(source, job, prepare=None):
    """prepare(raw, seed, friction), if given, changes the scene before the trials of each seed."""
    friction, seeds = job
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    prior = read_json(source / "protocol.json")
    env = gym.make(ENV_ID)
    rows = []
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, friction)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        controller = partial(DoseController, **controller_from(prior).keywords)
        for seed in seeds:
            if prepare:
                prepare(raw, seed, friction)
            start = wide_start(seed)
            for slot in SLOTS:
                direction, profile = training_force(seed, friction, slot)
                run, agent, yaw = run_episode(env, seed, hold, "feedback", Drive(**prior["drive"]), groups, actuators, start,
                                              Pulse(direction, 0., len(profile)), controller=controller, reset_scene=reset,
                                              pulse_profile_n=profile)
                alarms = np.flatnonzero(agent.alarms)
                fell = compute_outcomes(run, start, yaw=yaw)[0]["dropped"]
                fell = fell or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m)
                rows.append({"seed": seed, "friction": friction, "profile": slot, "start": start, "length": len(profile), "fell": fell,
                             "direction": np.array(direction), "peak_n": max(profile), "dv": int(alarms[0]) if len(alarms) else -1,
                             "tactile": run.states[:STEPS, -TOUCH_CHANNELS:].astype(np.float32)})
    finally:
        env.close()
    return rows


def collect(args, prepare=None):
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = TRAIN_SEEDS + VALIDATION_SEEDS
    jobs = [(mu, seeds[i:i + 8]) for i in range(0, len(seeds), 8) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for block in pool.map(partial(collect_block, args.source, prepare=prepare), jobs) for row in block]
    np.savez_compressed(args.output / "nominal.npz", **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
    print(f"{len(rows)} trajectories, {sum(row['fell'] for row in rows)} falls")


def quality(data, alarm, rows):
    """Alarm quality on nominal trajectories, so it equals the first alarm of the closed loop."""
    delay, fell = (alarm - data["start"])[rows], data["fell"][rows]
    after = (alarm[rows] >= 0) & (delay > 0)
    return {"trials": int(rows.sum()), "alarms": int((alarm[rows] >= 0).sum()), "falls": int(fell.sum()),
            "falls_silent": int((fell & (alarm[rows] < 0)).sum()),
            "median_delay_in_falls": float(np.median(delay[after & fell])) if (after & fell).any() else None,
            "p90_delay_in_falls": float(np.quantile(delay[after & fell], .9)) if (after & fell).any() else None}


def train(args):
    channels = sensor_channels(ENV_ID)
    with np.load(args.output / "nominal.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    chosen = np.isin(data["seed"], TRAIN_SEEDS)
    noise = np.stack([slot_noise(*key) for key in zip(data["seed"], data["friction"], data["profile"])], axis=1)
    noisy = add_noise(data["tactile"], noise)
    inputs, frame = touch_features(noisy, channels), np.arange(STEPS)[None, :]
    pushed, start = data["profile"] != "control", data["start"][:, None]
    end = start + data["length"][:, None]
    target = (pushed[:, None] & (frame > start) & (frame <= end)).astype(np.float32)
    # After a force ends, its aftermath is neither a new force nor a quiet grasp.
    weight = (~pushed[:, None] | (frame <= end)).astype(np.float32) * (frame >= STABLE_SAMPLES)
    weight = np.where((target > 0) & data["fell"][:, None], FALL_WEIGHT, weight).astype(np.float32)
    center, scale = inputs[chosen].mean(axis=(0, 1)), np.maximum(inputs[chosen].std(axis=(0, 1)), .05)
    with ProcessPoolExecutor(max_workers=len(NET_SEEDS)) as pool:
        weights = list(pool.map(partial(fit, data["tactile"][chosen], channels, target[chosen], weight[chosen], center, scale, True), NET_SEEDS))
    path = args.output / "touch_alarm-multidirection.pt"
    torch.save(weights, path)

    held = {key: value[~chosen] for key, value in data.items()}
    reading, control = noisy[~chosen], held["profile"] == "control"
    ready = touch_ready(reading, channels)
    score = lambda file: np.where(ready, score_all(OnlineTouchAlarm(file, channels).nets, inputs[~chosen]), -np.inf)
    new, old = score(path), score(args.previous / "touch_alarm-noisy.pt")
    for row in range(3):
        online = OnlineTouchAlarm(path, channels)
        steps = np.array([online(frame) for frame in reading[row]])
        np.testing.assert_allclose(steps[ready[row]], new[row][ready[row]], atol=1e-5)
    budget = int((held["dv"][control] >= 0).sum()) // 2
    threshold = float(np.nextafter(np.sort(new[control].max(axis=1))[::-1][budget], np.inf))
    alarms = {"dv": held["dv"], "old_touch": first(old >= read_json(args.previous / "offline-noisy.json")["candidates"]["half_dv"]["threshold"]),
              "new_touch": first(new >= threshold)}
    direction = held["direction"]
    groups = {"control": control, "known": held["profile"] == "known", "random": ~control & (held["profile"] != "known"),
              "random_mostly_+y": ~control & (direction[:, 1] > .8), "random_mostly_up": ~control & (direction[:, 2] > .8) & (held["profile"] != "known"),
              "random_mostly_-y": ~control & (direction[:, 1] < -.8), "random_down": ~control & (direction[:, 2] < -.5)}
    report = {"threshold": threshold, "threshold_rule": "Half of the dv control alarms on validation seeds, as for the previous alarm",
              "groups": {name: {arm: quality(held, alarm, rows) for arm, alarm in alarms.items()} for name, rows in groups.items()}}
    write_json(args.output / "offline.json", report)
    print(json.dumps(report["groups"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "train"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--previous", type=Path, default=Path("results/touch-alarm-confirmation-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/multidirection-alarm-v1"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (collect if args.phase == "collect" else train)(args)


if __name__ == "__main__":
    main()
