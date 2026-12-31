"""Replace the exact cube orientation of the controller with an estimate from touch, joint angles and past commands.

The controller uses the cube yaw twice: in the turning drive from frame 15 and in the correction after the alarm.
needs:   degrade the exact yaw in closed loop on used seeds, to learn how accurate an estimate must be.
collect: record closed-loop trials, first driven by degraded yaws, then (--estimator) by the previous estimator.
train:   fit causal recurrent networks to the cube yaw on every recorded round.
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

from analyze_stable_support_frames import sensor_channels
from record_rollout import PULSE_START_STEP
from run_alarm_intervention import (
    ACTUATORS, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, matched_reset, read_json, run_episode, sensor_groups,
    write_json,
)
from run_catch_resume_confirmation import falls_later
from run_closed_loop import DROP_DEPTH_M, TARGET_DEG, compute_outcomes
from run_touch_alarm_confirmation import NewTouchController
from run_touch_generalization import KNOWN, UNSEEN
from run_touch_loop_pilot import PilotController, TouchEnsemble
from search_recovery_ceiling import EXTRA
from train_multidirection_alarm import SLOTS, training_force
from train_touch_alarm import TOUCH_CHANNELS, OnlineTouchAlarm, add_noise, touch_features, wide_start
from tune_catch_resume import FINGERS, correction


TRAIN_SEEDS, VALIDATION_SEEDS = tuple(range(24000, 24768)), tuple(range(24768, 24896))
NEEDS_SEEDS = tuple(range(21500, 21532))   # Already opened in the generalization test.
JOINT_NOISE_RAD, JOINT_OFFSET_RAD = .005, .02   # Per frame, and constant per joint and trial.
JOINTS, ACTIONS = 24, 20
NET_SEEDS = (300, 301, 302)
HIDDEN, EPOCHS, YAW_SCALE = 96, 40, 10.


def random_state(*key):
    return np.random.default_rng(np.random.SeedSequence([int(value) for value in key]))


def trial_noise(seed, friction, index):
    """Touch noise for every frame and channel, joint noise and joint offsets of one trial."""
    rng = random_state(seed, round(100 * float(friction)), index, 53)
    return (rng.standard_normal((2, STEPS + EXTRA, TOUCH_CHANNELS), dtype=np.float32),
            JOINT_NOISE_RAD * rng.standard_normal((STEPS + EXTRA, JOINTS)) + JOINT_OFFSET_RAD * rng.standard_normal(JOINTS))


class DegradedYaw:
    """Exact yaw with a constant offset, frame noise and delay. Blind assumes that the cube is always at the target."""

    def __init__(self, offset=0., noise=0., delay=0, blind=False, rng=None):
        self.offset, self.noise, self.delay, self.blind, self.rng, self.past = offset, noise, delay, blind, rng, []

    def __call__(self, frame, exact, *_):
        self.past.append(exact)
        if self.blind:
            return TARGET_DEG
        late = [value for value in self.past[:len(self.past) - self.delay] if np.isfinite(value)]
        return (late[-1] if late else 0.) + self.offset + (self.noise * self.rng.standard_normal() if self.noise else 0.)


class YawController(NewTouchController):
    """Same drive, alarm and maneuver, but every use of the cube yaw reads the given source."""

    def __init__(self, *args, yaw_source, joint_noise, maneuver=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.source, self.joint_noise, self.maneuver, self.estimates, self.inputs = yaw_source, joint_noise, maneuver, [], []
        model = self.raw.model
        names = [model.joint(i).name for i in range(model.njnt)]
        self.joint_adr = [model.jnt_qposadr[i] for i, name in enumerate(names) if name.startswith("robot")]
        assert len(self.joint_adr) == JOINTS
        self.last_action = np.zeros(ACTIONS)

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        result = super().alarm_decision(gate, speed, tactile, peaks, yaw, position)
        frame = len(self.modes)
        reading = add_noise(np.asarray(tactile, dtype=np.float32), self.touch_noise[:, frame])
        joints = self.data.qpos[self.joint_adr] + self.joint_noise[frame]
        self.inputs.append(np.concatenate((reading, joints, self.last_action)).astype(np.float32))
        self.estimates.append(self.source(frame, yaw, self.inputs[-1]))
        return result if self.maneuver else (result[0], False)

    def drive_proposal(self, yaw):
        return super().drive_proposal(self.estimates[-1])

    def __call__(self, tactile, action):
        frame = len(self.modes)
        action = PilotController.__call__(self, tactile, action)
        alarms = np.flatnonzero(self.alarms)
        if len(alarms):
            action[FINGERS] = np.clip(action[FINGERS] + correction(self.theta, frame - alarms[0], self.estimates[-1]), -1, 1)
        self.last_action = action.copy()
        return action


class YawNet(nn.Module):
    """Causal: the estimate at a frame uses only that frame and earlier ones."""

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


def yaw_features(inputs, channels):
    touch, rest = inputs[..., :TOUCH_CHANNELS], inputs[..., TOUCH_CHANNELS:]
    return np.concatenate((touch_features(touch, channels), rest), axis=-1).astype(np.float32)


class EstimatedYaw:
    def __init__(self, path, channels):
        self.channels, self.nets = channels, []
        for weights in torch.load(path, weights_only=True):
            net = YawNet(weights["center"], weights["scale"])
            net.load_state_dict(weights)
            self.nets.append(net.eval())
        self.restart()

    def restart(self):
        self.states = [None] * len(self.nets)
        return self

    @torch.no_grad()
    def __call__(self, frame, exact, inputs):
        x = torch.from_numpy(yaw_features(inputs, self.channels))[None, None]
        values = []
        for i, net in enumerate(self.nets):
            value, self.states[i] = net(x, self.states[i])
            values.append(float(value))
        return YAW_SCALE * float(np.mean(values))


class Bench:
    """One environment at one friction that runs trials of the touch-triggered maneuver with any yaw source."""

    def __init__(self, args, friction, estimators=()):
        torch.set_num_threads(1)
        gym.register_envs(gymnasium_robotics)
        prior = read_json(args.source / "protocol.json")
        self.env = gym.make(ENV_ID)
        raw = self.env.unwrapped
        self.friction, self.groups, self.drive = friction, sensor_groups(raw), Drive(**prior["drive"])
        channels = [self.groups[digit] for digit in ACTUATORS]
        self.actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        self.reset = matched_reset(raw.model, friction)
        self.hold = np.zeros((STEPS, *self.env.action_space.shape), dtype=self.env.action_space.dtype)
        self.common = dict(
            arm="yoked", scheduled=None, delay=0, theta=np.array(read_json(args.maneuver)["parameters"]),
            ensemble=TouchEnsemble(args.pilot / "touch_ensemble.npz"), detectors=read_json(args.pilot / "frozen-before-pilot.json")["detectors"],
            alarm=OnlineTouchAlarm(args.alarm / "touch_alarm-multidirection.pt", channels),
            new_threshold=read_json(args.alarm / "offline.json")["threshold"], **controller_from(prior).keywords)
        self.estimators = [EstimatedYaw(path, channels) for path in estimators]

    def run(self, seed, force, source, noise, maneuver=True, controller=YawController):
        """Return the rollout, the agent, the exact yaw, the force onset and whether the cube fell, up to one second later."""
        direction, profile = force
        start = wide_start(seed)
        controller = partial(controller, yaw_source=source, noise=noise[0], joint_noise=noise[1], maneuver=maneuver, **self.common)
        run, agent, yaw = run_episode(self.env, seed, self.hold, "feedback", self.drive, self.groups, self.actuators, start,
                                      Pulse(direction, 0., len(profile)), controller=controller, reset_scene=self.reset, pulse_profile_n=profile)
        outcome, _ = compute_outcomes(run, start, yaw=yaw)
        alarms = np.flatnonzero(agent.alarms)
        exact, estimate = yaw[PULSE_START_STEP:STEPS], np.array(agent.estimates[PULSE_START_STEP:STEPS])
        row = {"seed": seed, "friction": self.friction, "force_start": start, "alarm_frame": int(alarms[0]) if len(alarms) else None,
               "goal_reached": outcome["goal_reached"], "final_yaw_error_deg": outcome["final_yaw_error_deg"],
               "estimate_error_deg": float(np.abs((estimate - exact + 180) % 360 - 180).mean()),
               "final_estimate_error_deg": float((estimate[-1] - exact[-1] + 180) % 360 - 180),
               "fell": outcome["dropped"] or falls_later(self.env, agent, self.hold[0], run.motion.cube_above_palm_m)}
        return row, run, agent, yaw


NEEDS = {"exact": {}, "offset_1": {"offset": 1.}, "offset_2": {"offset": 2.}, "offset_4": {"offset": 4.}, "offset_8": {"offset": 8.},
         "noise_4": {"noise": 4.}, "delay_3": {"delay": 3}, "blind": {"blind": True}}


def needs_block(args, job):
    friction, seeds = job
    bench, rows = Bench(args, friction), []
    forces = {**KNOWN, "y+_same": UNSEEN["y+_same"], "x+up_same": UNSEEN["x+up_same"]}
    for seed in seeds:
        for i, (name, force) in enumerate(forces.items()):
            for arm, spec in NEEDS.items():
                rng = random_state(seed, round(100 * friction), i, 59)
                spec = {**spec, "offset": spec.get("offset", 0.) * rng.standard_normal(), "rng": rng}
                rows.append({"arm": arm, "force": name, **bench.run(seed, force, DegradedYaw(**spec), trial_noise(seed, friction, 900 + i))[0]})
    return rows


def spread(args, block, seeds, size):
    jobs = [(mu, seeds[i:i + size]) for i in range(0, len(seeds), size) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return [row for part in pool.map(partial(block, args), jobs) for row in part]


def needs(args):
    rows = spread(args, needs_block, NEEDS_SEEDS, 4)
    report = {}
    for arm in NEEDS:
        own = [row for row in rows if row["arm"] == arm]
        report[arm] = {"trials": len(own), "falls": sum(row["fell"] for row in own), "goals": sum(row["goal_reached"] for row in own),
                       "goals_by_force": {force: sum(row["goal_reached"] for row in own if row["force"] == force) for force in dict.fromkeys(row["force"] for row in own)}}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "needs.json", {"seeds": NEEDS_SEEDS, "degradations": "Standard deviation in degrees across trials (offset) or frames (noise); delay in 40 ms frames", "arms": report})
    print(json.dumps(report, indent=None))


def collect_block(args, job, prepare=None):
    """prepare(raw, seed, friction, round), if given, changes the scene before the trials of each seed."""
    friction, seeds = job
    bench, rows = Bench(args, friction, [args.estimator] if args.estimator else []), []
    for seed in seeds:
        if prepare:
            prepare(bench.env.unwrapped, seed, friction, args.round)
        for i, slot in enumerate(SLOTS):
            rng = random_state(seed, round(100 * friction), i, 61, args.round)
            if bench.estimators:
                source = bench.estimators[0].restart()
            else:
                source = DegradedYaw(offset=rng.choice([0., 3., 8.]) * rng.standard_normal(), noise=rng.choice([0., 3.]),
                                     blind=rng.random() < .15, rng=rng)
            row, run, agent, yaw = bench.run(seed, training_force(seed, friction, slot), source, trial_noise(seed, friction, 10 * args.round + i),
                                             maneuver=rng.random() < .85)
            fallen = run.motion.cube_above_palm_m[:STEPS] <= -DROP_DEPTH_M
            rows.append({**row, "alarm_frame": -1 if row["alarm_frame"] is None else row["alarm_frame"], "slot": slot,
                         "inputs": np.stack(agent.inputs[:STEPS]), "yaw": yaw[:STEPS].astype(np.float32),
                         "estimate": np.array(agent.estimates[:STEPS], dtype=np.float32),
                         "valid": ~np.maximum.accumulate(fallen) & (np.arange(STEPS) >= PULSE_START_STEP)})
    return rows


def collect(args, prepare=None):
    rows = spread(args, partial(collect_block, prepare=prepare), TRAIN_SEEDS + VALIDATION_SEEDS, 8)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"round-{args.round}.npz").open("xb") as file:
        np.savez(file, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
    print(f"round {args.round}: {len(rows)} trials, {sum(row['fell'] for row in rows)} falls, {sum(row['goal_reached'] for row in rows)} goals")


def load_rounds(folder, channels):
    """Labels of every round in memory, and the network inputs in one file that all training processes share."""
    paths, blocks = sorted(folder.glob("round-*.npz")), []
    for path in paths:
        with np.load(path) as saved:
            blocks.append({**{key: saved[key] for key in saved.files if key != "inputs"},
                           "round": np.full(len(saved["seed"]), int(path.stem.split("-")[1]))})
    data = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    data["valid"] &= np.abs(data["yaw"]) <= 60
    size = yaw_features(np.zeros((1, TOUCH_CHANNELS + JOINTS + ACTIONS), dtype=np.float32), channels).shape[-1]
    features = np.lib.format.open_memmap(folder / "features.npy", "w+", np.float16, (len(data["seed"]), STEPS, size))
    first = 0
    for path in paths:
        with np.load(path) as saved:
            inputs = saved["inputs"]
        for part in np.array_split(inputs, 8):
            features[first:first + len(part)] = yaw_features(part, channels)
            first += len(part)
    features.flush()
    return data


def fit(folder, target, mask, chosen, center, scale, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    features, index = np.load(folder / "features.npy", mmap_mode="r"), np.flatnonzero(chosen)
    y, valid = torch.from_numpy(target[chosen] / YAW_SCALE).float(), torch.from_numpy(mask[chosen])
    net = YawNet(center, scale)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .004, total_steps=EPOCHS * int(np.ceil(len(y) / 128)))
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            x = torch.from_numpy(features[index[rows.numpy()]].astype(np.float32))
            loss = nn.functional.huber_loss(net(x)[0][valid[rows]], y[rows][valid[rows]], delta=.5)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            schedule.step()
    return net.state_dict()


@torch.no_grad()
def train(args):
    channels = sensor_channels(ENV_ID)
    data = load_rounds(args.output, channels)
    features = np.load(args.output / "features.npy", mmap_mode="r")
    chosen = np.isin(data["seed"], TRAIN_SEEDS)
    part = features[np.flatnonzero(chosen)[::8]].astype(np.float32)
    center, scale = part.mean(axis=(0, 1)), np.maximum(part.std(axis=(0, 1)), .02)
    with ProcessPoolExecutor(max_workers=len(NET_SEEDS)) as pool:
        weights = list(pool.map(partial(fit, args.output, data["yaw"], data["valid"], chosen, center, scale), NET_SEEDS))
    last = int(data["round"].max())
    path = args.output / f"yaw-estimator-{last}.pt"
    torch.save(weights, path)
    held = {key: value[~chosen] for key, value in data.items()}
    x = torch.from_numpy(features[np.flatnonzero(~chosen)].astype(np.float32))
    estimator = EstimatedYaw(path, channels)
    estimate = YAW_SCALE * np.mean([net(x)[0].numpy() for net in estimator.nets], axis=0)
    with np.load(args.output / "round-0.npz") as saved:
        first = saved["inputs"][np.flatnonzero(~chosen)[0]]
    online = [estimator(frame, None, first[frame]) for frame in range(STEPS)]
    np.testing.assert_allclose(online, estimate[0], atol=.05)   # The training file rounds its inputs.
    # Without sensors: the mean yaw at each frame of the training trials.
    own = np.where(data["valid"][chosen], data["yaw"][chosen], np.nan)
    average = np.nan_to_num(np.nanmean(own, axis=0))
    recent = own[data["round"][chosen] == last]
    write_json(args.output / "average-yaw.json", {"use": "Control without sensors: mean yaw per frame of the training trials of the last round",
                                                  "yaw_deg": np.nan_to_num(np.nanmean(recent, axis=0)).tolist()})
    report = {}
    for name, rows in {**{f"round_{r}": held["round"] == r for r in range(last + 1)}, "last_round_fell": (held["round"] == last) & held["fell"]}.items():
        mask = held["valid"] & rows[:, None]
        end = rows & held["valid"][:, -1]
        error, blind = estimate - held["yaw"], average - held["yaw"]
        report[name] = {"trials": int(rows.sum()), "mean_abs_error_deg": float(np.abs(error[mask]).mean()), "average_trajectory_deg": float(np.abs(blind[mask]).mean()),
                        "final_mean_abs_error_deg": float(np.abs(error[end, -1]).mean()), "final_within_3_deg": float((np.abs(error[end, -1]) <= 3).mean()),
                        "final_average_trajectory_deg": float(np.abs(blind[end, -1]).mean()), "yaw_std_at_end_deg": float(held["yaw"][end, -1].std()),
                        "correlation": float(np.corrcoef(estimate[mask], held["yaw"][mask])[0, 1])}
    write_json(args.output / f"offline-{last}.json", report)
    (args.output / "features.npy").unlink()
    print(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("needs", "collect", "train"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--alarm", type=Path, default=Path("results/multidirection-alarm-v1"))
    parser.add_argument("--estimator", type=Path)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/yaw-estimator-v1"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"needs": needs, "collect": collect, "train": train}[args.phase](args)


if __name__ == "__main__":
    main()
