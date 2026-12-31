"""Tune the catch-and-resume maneuver on cubes of many sizes and weights, pushed sideways, upwards and at random.

Same 57 parameters, cost and optimizer as tune_catch_resume.py. The alarm and the yaw come from the deployed networks, so the
maneuver is tuned with their delays and errors. Tested sides, weights and reserved push directions never appear.

prepare: run the current maneuver and save the complete state of every trial at its alarm.
tune:    optimize on the training seeds, starting at the current maneuver, and select on the validation seeds.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch

from record_rollout import PULSE_START_STEP, STABLE_SAMPLES
from run_alarm_intervention import FRICTIONS, STEPS, read_json, write_json
from run_closed_loop import DROP_DEPTH_M, TARGET_DEG, TARGET_TOLERANCE_DEG
from run_new_cubes import CUBE_FIELDS, set_cube
from run_pause_regrasp import PalmYaw, next_drive_value
from search_recovery_ceiling import EXTRA
from train_multidirection_alarm import FRAMES, RESERVED, RESERVED_CONE_DEG, SCALE, linear_ramp, training_force
from train_touch_alarm import add_noise
from train_varied_cubes import vary_cube
from train_yaw_estimator import Bench, YawController, spread, trial_noise
from tune_catch_resume import ELITE, FINGERS, FLOOR, HIGH, LOW, N, POPULATION, SPREAD, correction, cost, describe


TRAIN_SEEDS, VALIDATION_SEEDS = tuple(range(28000, 28512)), tuple(range(28512, 28704))
SLOTS = ("known", "side_1", "side_2", "random_1", "random_2")
MAX_ELEVATION_DEG = 15
GENERATIONS, BATCH, FINALISTS = 24, 240, 6


def push(seed, friction, slot):
    """Direction and force profile of one trial. Side pushes are nearly horizontal."""
    if not slot.startswith("side"):
        return training_force(seed, friction, slot)
    rng = np.random.default_rng(np.random.SeedSequence([seed, round(100 * friction), SLOTS.index(slot), 71]))
    while True:
        angle, rise = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(-MAX_ELEVATION_DEG, MAX_ELEVATION_DEG))
        direction = np.array([np.cos(rise) * np.cos(angle), np.cos(rise) * np.sin(angle), np.sin(rise)])
        if max(direction @ np.array(axis) for axis in RESERVED.values()) < np.cos(np.radians(RESERVED_CONE_DEG)):
            break
    scale = rng.uniform(*SCALE)
    return tuple(direction.tolist()), tuple(scale * value for value in linear_ramp(int(rng.integers(*FRAMES))))


class SnapshotController(YawController):
    """Save everything needed to continue the trial from the first alarm with another maneuver."""

    snapshot = None

    def __call__(self, tactile, action):
        previous = self.last_action.copy()
        action = super().__call__(tactile, action)
        if self.snapshot is None and any(self.alarms):
            kind = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(self.raw.model, kind))
            mujoco.mj_getState(self.raw.model, self.data, state, kind)
            self.snapshot = {"state": state, "estimate": self.estimates[-1], "drive": previous[self.actuators["lf"]],
                             "memory": np.stack([own.numpy().reshape(-1) for own in self.source.states])}
        return action


def cube_values(raw):
    return np.concatenate([getattr(raw.model, name).ravel() for name in CUBE_FIELDS])


def cube_places(raw):
    """Positions of the model values that depend on the cube. Everything else is the same in every trial."""
    set_cube(raw, 1., 1.)
    nominal = cube_values(raw)
    set_cube(raw, .87, .43)
    places = np.flatnonzero(cube_values(raw) != nominal)
    set_cube(raw, 1., 1.)
    return places, np.delete(nominal, places)


def put_cube(raw, places, values):
    first = 0
    for name in CUBE_FIELDS:
        field = getattr(raw.model, name)
        own = (places >= first) & (places < first + field.size)
        field.reshape(-1)[places[own] - first] = values[own]
        first += field.size


def prepare_block(args, job):
    friction, seeds = job
    bench, rows = Bench(args, friction, [args.model]), []
    raw = bench.env.unwrapped
    places, fixed = cube_places(raw)
    for seed in seeds:
        vary_cube(raw, seed, friction)
        values = cube_values(raw)
        np.testing.assert_array_equal(np.delete(values, places), fixed)
        for i, slot in enumerate(SLOTS):
            direction, profile = push(seed, friction, slot)
            row, run, agent, _ = bench.run(seed, (direction, profile), bench.estimators[0].restart(), trial_noise(seed, friction, 700 + i),
                                           controller=SnapshotController)
            force = np.zeros((STEPS + EXTRA, 3))
            force[row["force_start"]:row["force_start"] + len(profile)] = np.outer(profile, direction)[:STEPS + EXTRA - row["force_start"]]
            force[STEPS:] = 0
            rows.append({**{key: row[key] for key in ("seed", "friction", "fell", "goal_reached")}, "slot": slot, "slot_index": i,
                         "alarm": -1 if row["alarm_frame"] is None else row["alarm_frame"], "force_start": row["force_start"], "force": force,
                         "reference": np.r_[run.motion.palm_quat[PULSE_START_STEP], run.motion.cube_quat[PULSE_START_STEP]],
                         "side": raw.model.geom("object").size[0], "mass": raw.model.body("object").mass[0], "cube": values[places], **(agent.snapshot or {})})
    return rows


def prepare(args):
    rows = spread(args, prepare_block, args.train_seeds + args.validation_seeds, 4)
    alarmed = [row for row in rows if row["alarm"] >= 0]
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "states.npz", **{key: np.stack([row[key] for row in alarmed]) for key in alarmed[0]})
    counts = {name: {"trials": len(own), "falls": sum(row["fell"] for row in own), "turns": int(sum(row["goal_reached"] for row in own)),
                     "falls_without_alarm": sum(row["fell"] and row["alarm"] < 0 for row in own)}
              for name in SLOTS for own in [[row for row in rows if row["slot"] == name]]}
    write_json(args.output / "prepared.json", counts)
    print(f"{len(rows)} trials, {len(alarmed)} with alarm", json.dumps(counts, indent=1))


WORLD = {}


def start_worker(args, path):
    with np.load(path) as saved:
        WORLD.update({key: saved[key] for key in saved.files})
    WORLD["benches"] = {mu: Bench(args, mu, [args.model]) for mu in FRICTIONS}
    WORLD["places"] = cube_places(WORLD["benches"][FRICTIONS[0]].env.unwrapped)[0]


@lru_cache(maxsize=4096)
def noise_of(seed, friction, index):
    return trial_noise(seed, friction, 700 + index)


def simulate(theta, index):
    """Return fall within the trial, fall within one more second, yaw success and final yaw error."""
    friction = float(WORLD["friction"][index])
    bench = WORLD["benches"][friction]
    raw, source = bench.env.unwrapped, bench.estimators[0].restart()
    model, data = raw.model, raw.data
    put_cube(raw, WORLD["places"], WORLD["cube"][index])
    cube, palm = model.body("object").id, model.body("robot0:palm").id
    if "joints" not in WORLD:
        WORLD["joints"] = [model.jnt_qposadr[i] for i in range(model.njnt) if model.joint(i).name.startswith("robot")]
    mujoco.mj_setState(model, data, WORLD["state"][index], mujoco.mjtState.mjSTATE_INTEGRATION)
    source.states = [torch.from_numpy(own.copy())[None, None] for own in WORLD["memory"][index]]
    touch_noise, joint_noise = noise_of(int(WORLD["seed"][index]), friction, int(WORLD["slot_index"][index]))
    reference = PalmYaw(WORLD["reference"][index][:4], WORLD["reference"][index][4:])
    estimate, value, alarm = float(WORLD["estimate"][index]), float(WORLD["drive"][index]), int(WORLD["alarm"][index])
    joint, low, fell_frame, errors = bench.actuators["lf"], 0, None, []
    for frame in range(alarm, STEPS + EXTRA):
        if frame > alarm:
            tactile = data.sensordata[raw._touch_sensor_id].astype(np.float32)
            joints = data.qpos[WORLD["joints"]] + joint_noise[frame]
            estimate = source(frame, None, np.concatenate((add_noise(tactile, touch_noise[:, frame]), joints, action)).astype(np.float32))
        value = next_drive_value(bench.drive, value, estimate)
        action = np.zeros(20, dtype=np.float32)
        action[joint] = value
        action[FINGERS] = np.clip(action[FINGERS] + correction(theta, frame - alarm, estimate), -1, 1)
        raw._set_action(action)
        data.xfrc_applied[cube, :3] = WORLD["force"][index][frame]
        mujoco.mj_step(model, data, nstep=raw.n_substeps)
        data.xfrc_applied[cube, :3] = 0
        yaw = reference(data.xquat[palm], data.xquat[cube])
        errors.append(abs((yaw - TARGET_DEG + 180) % 360 - 180))
        low = low + 1 if data.xpos[cube, 2] - data.xpos[palm, 2] <= -DROP_DEPTH_M else 0
        if low == STABLE_SAMPLES:
            fell_frame = frame + 1
            break
    final = errors[STEPS - alarm - STABLE_SAMPLES:STEPS - alarm]
    fell = fell_frame is not None and fell_frame <= STEPS
    return fell, fell_frame is not None, bool(not fell and max(final) <= TARGET_TOLERANCE_DEG), 30. if fell else final[-1]


def simulate_many(job):
    theta, indices = job
    return np.array([simulate(theta, i) for i in indices], dtype=float)


def evaluate(pool, thetas, indices, size=16):
    jobs = [(theta, indices[i:i + size]) for theta in thetas for i in range(0, len(indices), size)]
    return np.concatenate(list(pool.map(simulate_many, jobs))).reshape(len(thetas), len(indices), 4)


def tune(args):
    path = args.output / "states.npz"
    with np.load(path) as saved:
        seed, fell, goal, slot = (saved[key] for key in ("seed", "fell", "goal_reached", "slot"))
    current = np.array(read_json(args.maneuver)["parameters"])
    train = np.isin(seed, TRAIN_SEEDS)
    rng = np.random.default_rng(41203)
    strata = [np.flatnonzero(train & fell), np.flatnonzero(train & ~fell)]

    def batch(size):
        """A third of each batch are falls of the current maneuver, weighted back to their share."""
        first = min(size // 3, len(strata[0]))
        picks = [rng.choice(strata[0], first, replace=False), rng.choice(strata[1], size - first, replace=False)]
        weight = np.concatenate([np.full(len(p), len(s) / len(p)) for p, s in zip(picks, strata)])
        order = rng.permutation(size)
        return np.concatenate(picks)[order], weight[order]

    history = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(args, path)) as pool:
        some = np.arange(0, len(seed), max(1, len(seed) // 600))
        repeated = evaluate(pool, [current], some)[0]
        same = (repeated[:, 1] == fell[some]) & (repeated[:, 2] == goal[some])
        print(f"fast simulator equals the full controller in {same.sum()} of {len(some)} trials", flush=True)
        assert same.all()
        if args.check:
            return
        mean, spread_ = current.copy(), .7 * SPREAD
        candidates = [current.copy()]
        for generation in range(GENERATIONS):
            indices, weight = batch(BATCH)
            population = np.clip(mean + spread_ * rng.standard_normal((POPULATION, len(mean))), LOW, HIGH)
            population[0], population[1] = mean, current
            results = evaluate(pool, population, indices)
            values = cost(results, weight)
            best = population[np.argsort(values)[:ELITE]]
            history.append({"generation": generation, "mean_cost": float(values[0]), "current_cost": float(values[1]), "best_cost": float(values.min()),
                            **describe(results[0], weight), "current": describe(results[1], weight)})
            print(json.dumps(history[-1]), flush=True)
            mean = .3 * mean + .7 * best.mean(axis=0)
            spread_ = np.maximum(.3 * spread_ + .7 * best.std(axis=0), FLOOR)
            candidates.append(mean.copy())
        finalists = [candidates[0], *candidates[-FINALISTS:], np.mean(candidates[-FINALISTS:], axis=0)]
        validation = np.flatnonzero(~train)
        results = evaluate(pool, finalists, validation)
        values = cost(results, np.ones(len(validation)))
    pick = int(values.argmin())
    write_json(args.output / args.name, {
        "parameters": finalists[pick].tolist(), "drive": read_json(args.maneuver)["drive"], "history": history, "picked_finalist": pick,
        "validation": {"trials": len(validation), "costs": values.tolist(), "finalists": [describe(own) for own in results],
                       "by_push": {name: {"trials": int(rows.sum()), "current": describe(results[0][rows]), "picked": describe(results[pick][rows])}
                                   for name in SLOTS for rows in [slot[validation] == name]}},
        "schedule": dict(zip(("hold_frames", "release_frames", "posture_kept"), finalists[pick][3 * N:].tolist())),
    })
    report = read_json(args.output / args.name)
    print(json.dumps({key: report[key] for key in ("validation", "schedule", "picked_finalist")}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "tune"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--alarm", type=Path, default=Path("results/varied-cubes-v1"))
    parser.add_argument("--model", type=Path, default=Path("results/varied-cubes-v1/yaw-estimator.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/varied-maneuver-v1"))
    parser.add_argument("--name", default="tuned.json")
    parser.add_argument("--check", action="store_true", help="Only compare the fast simulator with the full controller")
    parser.add_argument("--limit", type=int, help="Only the first seeds, for checks")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.train_seeds, args.validation_seeds = TRAIN_SEEDS[:args.limit], VALIDATION_SEEDS[:args.limit and 1]
    (prepare if args.phase == "prepare" else tune)(args)


if __name__ == "__main__":
    main()
