"""Retrain the touch alarm to notice that an upward force has begun, whenever it arrives.

collect: record nominal trajectories (the hand keeps turning) with force onsets spread over frames 20-45.
train:   fit causal networks on the 92 touch channels with sensor noise and freeze thresholds on separate seeds.

Simulated touch has no noise. A network trained on it reads changes too small for a real sensor, so every alarm here
is trained, calibrated and tested on noisy readings. --clean trains without noise, only to show that failure.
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
from torch import nn

from record_rollout import MIN_SUPPORTING_FINGERS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, matched_reset, read_json, run_episode,
    sensor_groups, write_json,
)
from run_catch_resume_confirmation import falls_later
from run_closed_loop import compute_outcomes
from run_touch_loop_pilot import PROFILES, armed, first
from run_yaw_dose import DoseController
from search_recovery_ceiling import EXTRA


TRAIN_SEEDS, VALIDATION_SEEDS = tuple(range(20000, 20768)), tuple(range(20768, 21024))
ONSETS = (20, 46)
NET_SEEDS = (200, 201, 202)
HIDDEN, EPOCHS, FALL_WEIGHT = 48, 30, 3.
NOISE_N, NOISE_GAIN = .05, .05   # Additive and proportional noise per channel and frame.
TRAIN_NOISE_N, TRAIN_NOISE_GAIN = .08, .08   # Upper limits, drawn per trajectory.
PROFILE_IDS = {name: i for i, name in enumerate(PROFILES)}


def wide_start(seed):
    """Force onset, uniform over a range too wide for a fixed clock."""
    return int(np.random.default_rng(np.random.SeedSequence([seed, 21])).integers(*ONSETS))


def collect_block(source, job):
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
            start = wide_start(seed)
            for case, profile in PROFILES.items():
                run, agent, yaw = run_episode(env, seed, hold, "feedback", Drive(**prior["drive"]), groups, actuators, start,
                                              Pulse(DIRECTION, 0., len(profile)), controller=controller, reset_scene=reset,
                                              pulse_profile_n=profile)
                alarms = np.flatnonzero(agent.alarms)
                fell = compute_outcomes(run, start, yaw=yaw)[0]["dropped"]
                fell = fell or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m)
                rows.append({"seed": seed, "friction": friction, "profile": case, "start": start, "length": len(profile), "fell": fell,
                             "dv": int(alarms[0]) if len(alarms) else -1,
                             "tactile": run.states[:STEPS, -TOUCH_CHANNELS:].astype(np.float32)})
    finally:
        env.close()
    return rows


def collect(args):
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = TRAIN_SEEDS + VALIDATION_SEEDS
    jobs = [(mu, seeds[i:i + 16]) for i in range(0, len(seeds), 16) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for block in pool.map(partial(collect_block, args.source), jobs) for row in block]
    np.savez_compressed(args.output / "nominal.npz", **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
    print(f"{len(rows)} trajectories, {sum(row['fell'] for row in rows)} falls")


def sensor_noise(seed, friction, profile):
    """Reproducible noise of one trajectory: proportional and additive draws for every frame and channel."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), round(100 * float(friction)), PROFILE_IDS[str(profile)], 31]))
    return rng.standard_normal((2, STEPS + EXTRA, TOUCH_CHANNELS), dtype=np.float32)


def add_noise(tactile, noise, additive=NOISE_N, gain=NOISE_GAIN):
    return np.maximum(tactile * (1 + gain * noise[0]) + additive * noise[1], 0).astype(np.float32)


def touch_features(tactile, channels):
    """Log force of every channel, plus the peak and total of each finger. The last axis is the channel."""
    fingers = [tactile[..., group] for group in channels]
    summary = np.stack([part.max(axis=-1) for part in fingers] + [part.sum(axis=-1) for part in fingers], axis=-1)
    return np.log1p(10 * np.concatenate((tactile, summary), axis=-1)).astype(np.float32)


def touch_ready(tactile, channels):
    peaks = np.stack([tactile[..., group].max(axis=-1) for group in channels], axis=-1)
    return armed((peaks >= SUPPORT_THRESHOLD_N).sum(axis=-1) >= MIN_SUPPORTING_FINGERS)


class TouchNet(nn.Module):
    """Causal recurrent network: the score at a frame uses only that frame and earlier ones."""

    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.embed = nn.Sequential(nn.Linear(len(center), HIDDEN), nn.ReLU())
        self.memory = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, inputs, state=None):
        hidden, state = self.memory(self.embed((inputs - self.center) / self.scale), state)
        return self.head(hidden).squeeze(-1), state


class OnlineTouchAlarm:
    """Score one frame at a time with the average of the trained networks."""

    def __init__(self, path, channels):
        self.channels, self.nets = channels, []
        for weights in torch.load(path, weights_only=True):
            net = TouchNet(weights["center"], weights["scale"])
            net.load_state_dict(weights)
            self.nets.append(net.eval())
        self.restart()

    def restart(self):
        self.states = [None] * len(self.nets)
        return self

    @torch.no_grad()
    def __call__(self, tactile):
        inputs = torch.from_numpy(touch_features(np.asarray(tactile, dtype=np.float32), self.channels))[None, None]
        scores = []
        for i, net in enumerate(self.nets):
            logit, self.states[i] = net(inputs, self.states[i])
            scores.append(float(torch.sigmoid(logit)))
        return float(np.mean(scores))


@torch.no_grad()
def score_all(nets, inputs):
    return np.mean([torch.sigmoid(net(torch.from_numpy(inputs))[0]).numpy() for net in nets], axis=0)


def fit(tactile, channels, target, weight, center, scale, noisy, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net = TouchNet(center, scale)
    y, w, rng = torch.from_numpy(target), torch.from_numpy(weight), np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    batches = int(np.ceil(len(y) / 128))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .004, total_steps=EPOCHS * batches)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            batch = tactile[rows.numpy()]
            if noisy:
                level = rng.random((2, len(rows), 1, 1), dtype=np.float32)
                batch = add_noise(batch, rng.standard_normal((2, *batch.shape), dtype=np.float32),
                                  TRAIN_NOISE_N * level[0], TRAIN_NOISE_GAIN * level[1])
            # Random channel gain, so the alarm does not depend on exact force levels.
            x = torch.from_numpy(touch_features(batch, channels))
            x = x + .1 * torch.randn(len(rows), 1, x.shape[2])
            loss = nn.functional.binary_cross_entropy_with_logits(net(x)[0], y[rows], reduction="none")
            ((loss * w[rows]).sum() / w[rows].sum()).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            schedule.step()
    return net.state_dict()


def describe(data, alarm):
    """First-alarm quality on nominal trajectories, so it equals the alarm the closed loop will raise."""
    control, start = data["profile"] == "control", data["start"]
    ramp, delay = ~control, alarm - start
    detected = ramp & (alarm >= 0) & (delay > 0)
    return {"control_alarms": int((alarm[control] >= 0).sum()), "controls": int(control.sum()), "ramps": int(ramp.sum()),
            "before_force": int((ramp & (alarm >= 0) & (delay <= 0)).sum()), "detected": int(detected.sum()),
            "falls": int(data["fell"].sum()), "falls_silent": int((data["fell"] & (alarm < 0)).sum()),
            "falls_in_12_frames": int((data["fell"] & detected & (delay <= 12)).sum()),
            "median_delay": float(np.median(delay[detected])) if detected.any() else None}


def old_alarm(tactile, ready, channels, pilot):
    from run_touch_loop_pilot import TouchEnsemble, frame_features, stack_history
    peaks = np.stack([tactile[..., group].max(axis=-1) for group in channels], axis=-1).astype(float)
    score = TouchEnsemble(pilot / "touch_ensemble.npz").score(stack_history(frame_features(peaks)))
    return first(ready & (score >= read_json(pilot / "frozen-before-pilot.json")["detectors"]["touch"]["touch_threshold"]))


def train(args):
    from analyze_stable_support_frames import sensor_channels
    channels = sensor_channels(ENV_ID)
    with np.load(args.output / "nominal.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    chosen = np.isin(data["seed"], TRAIN_SEEDS)
    noise = np.stack([sensor_noise(*key)[:, :STEPS] for key in zip(data["seed"], data["friction"], data["profile"])], axis=1)
    noisy = data["tactile"] if args.clean else add_noise(data["tactile"], noise)
    inputs, frame = touch_features(noisy, channels), np.arange(STEPS)[None, :]
    ramp, start = data["profile"] != "control", data["start"][:, None]
    end = start + data["length"][:, None]
    target = (ramp[:, None] & (frame > start) & (frame <= end)).astype(np.float32)
    # After a force ends, its aftermath is neither a new force nor a quiet grasp.
    weight = (~ramp[:, None] | (frame <= end)).astype(np.float32) * (frame >= STABLE_SAMPLES)
    weight = np.where((target > 0) & data["fell"][:, None], FALL_WEIGHT, weight).astype(np.float32)
    center, scale = inputs[chosen].mean(axis=(0, 1)), np.maximum(inputs[chosen].std(axis=(0, 1)), .05)
    job = partial(fit, data["tactile"][chosen], channels, target[chosen], weight[chosen], center, scale, not args.clean)
    with ProcessPoolExecutor(max_workers=len(NET_SEEDS)) as pool:
        weights = list(pool.map(job, NET_SEEDS))
    name = "clean" if args.clean else "noisy"
    path = args.output / f"touch_alarm-{name}.pt"
    torch.save(weights, path)
    nets = [net.eval() for net in OnlineTouchAlarm(path, channels).nets]

    held = {key: value[~chosen] for key, value in data.items()}
    ready = touch_ready(noisy[~chosen], channels)
    score = np.where(ready, score_all(nets, inputs[~chosen]), -np.inf)
    # Replaying three trajectories frame by frame must give the same scores.
    for row in (0, 1, 2):
        online = OnlineTouchAlarm(path, channels)
        steps = np.array([online(frame) for frame in noisy[~chosen][row]])
        np.testing.assert_allclose(steps[ready[row]], score[row][ready[row]], atol=1e-5)
    control = held["profile"] == "control"
    peak = np.sort(score[control].max(axis=1))[::-1]
    reference = describe(held, held["dv"])
    candidates = {}
    for label, budget in (("quarter_dv", reference["control_alarms"] // 4), ("half_dv", reference["control_alarms"] // 2),
                          ("dv", reference["control_alarms"])):
        threshold = float(np.nextafter(peak[budget], np.inf))
        candidates[label] = {"threshold": threshold, **describe(held, first(score >= threshold))}
    # Thresholds stay fixed while the sensor noise changes.
    clean_ready = touch_ready(held["tactile"], channels)
    robustness = {}
    for additive, gain in ((0., 0.), (.01, .03), (.02, .05), (.05, .05), (.08, .08), (.12, .1)):
        reading = add_noise(held["tactile"], noise[:, ~chosen], additive, gain)
        scores = np.where(touch_ready(reading, channels), score_all(nets, touch_features(reading, channels)), -np.inf)
        robustness[f"{additive} N, {gain:.0%}"] = describe(held, first(scores >= candidates["half_dv"]["threshold"]))
    report = {"noise": None if args.clean else {"additive_n": NOISE_N, "gain": NOISE_GAIN}, "dv": reference,
              "old_touch_without_noise": describe(held, old_alarm(held["tactile"], clean_ready, channels, args.pilot)),
              "old_touch": describe(held, old_alarm(noisy[~chosen], ready, channels, args.pilot)),
              "candidates": candidates, "half_dv_under_other_noise": robustness}
    write_json(args.output / f"offline-{name}.json", report)
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "train"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/touch-alarm-v2"))
    parser.add_argument("--clean", action="store_true", help="Train without sensor noise, as a comparison")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (collect if args.phase == "collect" else train)(args)


if __name__ == "__main__":
    main()
