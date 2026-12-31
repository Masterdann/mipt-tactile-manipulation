"""Tune a catch-and-resume maneuver on the already opened confirmation cohort.

After an alarm the hand moves to a catching posture, holds it, releases part of it and keeps correcting the cube yaw:
    action = turning command + posture(t) + yaw feedback
prepare: save the simulator state of every alarmed trial at its alarm.   tune: optimize on train seeds, select on validation.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from record_rollout import PULSE_START_STEP, STABLE_SAMPLES
from run_alarm_intervention import DIRECTION, FRICTIONS, STEPS, read_json, write_json
from run_closed_loop import DROP_DEPTH_M, TARGET_DEG, TARGET_TOLERANCE_DEG
from run_pause_regrasp import ACTUATORS, Drive, PalmYaw, next_drive_value
from run_touch_loop_pilot import PROFILES
from search_recovery_ceiling import EXTRA, FIRST_STAGE, Case, open_env


FINGERS = slice(2, 20)
N = 18
YAW_SCALE_DEG = 10.
LOW = np.r_[np.full(3 * N, -1.2), 8, 1, 0]
HIGH = np.r_[np.full(3 * N, 1.2), 45, 25, 1]
SPREAD = np.r_[np.full(2 * N, .10), np.full(N, .10), 6, 5, .25]
FLOOR = np.r_[np.full(3 * N, .025), 1.5, 1.5, .06]
POPULATION, ELITE, GENERATIONS, BATCH = 48, 12, 18, 192
FALL_COST = 4.


def correction(theta, elapsed, yaw):
    """Finger offsets a given number of frames after the alarm."""
    first, second, gain = theta[:N], theta[N:2 * N], theta[2 * N:3 * N]
    hold, release, kept = theta[3 * N:]
    if elapsed < FIRST_STAGE:
        return first
    weight = 1 - (1 - kept) * np.clip((elapsed - hold) / release, 0, 1)
    error = np.clip(((TARGET_DEG - yaw + 180) % 360 - 180) / YAW_SCALE_DEG, -1, 1)
    return weight * second + gain * error


def load_trials(folder, alarms=("dv", "touch")):
    with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = {(r["seed"], r["friction"], r["profile"], r["arm"]): r for r in csv.DictReader(file)}
    trials = []
    for path in sorted(folder.glob("traces-*.npz")):
        with np.load(path) as block:
            actions, heights = block["actions"], block["cube_above_palm_m"]
            for i, key in enumerate(zip(block["seed"], block["friction"], block["profile"], block["arm"])):
                if key[3] != "continue":
                    continue
                for source in alarms:
                    own = rows[(*key[:3], source)]
                    if own["alarm_frame"]:
                        trials.append({
                            "seed": int(key[0]), "friction": float(key[1]), "profile": str(key[2]), "source": source,
                            "pulse_start": int(own["pulse_start"]), "alarm": int(own["alarm_frame"]),
                            "fell": rows[key]["dropped"] == "True", "goal": rows[key]["goal_reached"] == "True",
                            "current_fell": own["dropped"] == "True", "current_goal": own["goal_reached"] == "True",
                            "actions": actions[i], "heights": heights[i]})
    return trials


def prepare_block(trials):
    env, reset = open_env(trials[0]["friction"])
    joint = env.unwrapped.model.actuator(ACTUATORS["lf"]).id
    saved = []
    try:
        for item in trials:
            build = lambda frame: Case(env, reset, item["seed"], PROFILES[item["profile"]], item["pulse_start"],
                                       item["actions"], item["heights"], frame)
            anchor = build(PULSE_START_STEP)
            # Positions one substep behind the state, as the online controller reads them.
            reset(env, item["seed"])
            for step in range(PULSE_START_STEP):
                anchor.step(item["actions"][step], anchor.force[step])
            reference = np.r_[anchor.data.xquat[anchor.palm], anchor.data.xquat[anchor.cube]]
            case = build(item["alarm"])
            reset(env, item["seed"])
            for step in range(item["alarm"]):
                case.step(item["actions"][step], case.force[step])
            current = np.r_[case.data.xquat[case.palm], case.data.xquat[case.cube]]
            saved.append((case.state, case.force, reference, current, item["actions"][item["alarm"] - 1][joint]))
    finally:
        env.close()
    return [np.stack(column) for column in zip(*saved)]


def prepare(args):
    trials = load_trials(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    trials.sort(key=lambda item: (item["friction"], item["seed"]))
    blocks = [own[i:i + 64] for mu in FRICTIONS for own in [[t for t in trials if t["friction"] == mu]] for i in range(0, len(own), 64)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        columns = [np.concatenate(parts) for parts in zip(*pool.map(prepare_block, blocks))]
    flat = [item for block in blocks for item in block]
    names = ("seed", "friction", "profile", "source", "pulse_start", "alarm", "fell", "goal", "current_fell", "current_goal")
    np.savez_compressed(args.output / "states.npz", **dict(zip(("state", "force", "reference", "current", "drive"), columns)),
                        **{name: np.array([item[name] for item in flat]) for name in names})
    print(f"{len(flat)} alarmed trials saved")


WORLD = {}


def start_worker(path, drive):
    with np.load(path) as saved:
        WORLD.update({key: saved[key] for key in saved.files})
    WORLD["drive_law"] = Drive(**drive)
    WORLD["envs"] = {mu: open_env(mu) for mu in FRICTIONS}


def simulate(theta, index):
    """Return fall within the trial, fall within one more second, yaw success and final yaw error."""
    env, _ = WORLD["envs"][float(WORLD["friction"][index])]
    raw = env.unwrapped
    model, data = raw.model, raw.data
    cube, palm = model.body("object").id, model.body("robot0:palm").id
    joint = model.actuator(ACTUATORS["lf"]).id
    mujoco.mj_setState(model, data, WORLD["state"][index], mujoco.mjtState.mjSTATE_INTEGRATION)
    reference = PalmYaw(WORLD["reference"][index][:4], WORLD["reference"][index][4:])
    yaw = reference(WORLD["current"][index][:4], WORLD["current"][index][4:])
    value, alarm, force = float(WORLD["drive"][index]), int(WORLD["alarm"][index]), WORLD["force"][index]
    low, fell_frame, errors = 0, None, []
    for frame in range(alarm, STEPS + EXTRA):
        value = next_drive_value(WORLD["drive_law"], value, yaw)
        action = np.zeros(20, dtype=np.float32)
        action[joint] = value
        if theta is not None:
            action[FINGERS] = np.clip(action[FINGERS] + correction(theta, frame - alarm, yaw), -1, 1)
        raw._set_action(action)
        data.xfrc_applied[cube, :3] = force[frame] * np.asarray(DIRECTION)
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
    results = np.concatenate(list(pool.map(simulate_many, jobs)))
    return results.reshape(len(thetas), len(indices), 4)


def cost(results, weight):
    late, goal, error = results[..., 1], results[..., 2], results[..., 3]
    value = FALL_COST * late + (1 - late) * (.6 * (1 - goal) + .4 * np.minimum(error / 12, 1))
    return (value * weight).sum(axis=-1) / weight.sum()


def describe(results, weight=None):
    weight = np.ones(results.shape[0]) if weight is None else weight
    return {name: float(100 * (results[:, i] * weight).sum() / weight.sum()) for i, name in enumerate(("fall_pct", "late_fall_pct", "goal_pct"))}


def tune(args):
    path = args.output / "states.npz"
    with np.load(path) as saved:
        seed, fell = saved["seed"], saved["fell"]
        before = {key: saved[key] for key in ("goal", "current_fell", "current_goal", "source")}
    drive = read_json(args.source / "protocol.json")["drive"]
    seeds = np.unique(seed)
    train = np.isin(seed, seeds[np.arange(len(seeds)) % 3 != 2])
    with np.load(args.search / "solutions.npz") as saved:
        rows = saved["transfer_rows"]
        postures = saved["offsets"][rows].reshape(-1, 2, 20)[:, :, FINGERS].reshape(len(rows), -1)
    with (args.search / "searches.csv").open(newline="", encoding="utf-8") as file:
        origin = np.array([int(row["seed"]) for row in csv.DictReader(file)])[rows]
    # Only postures found on train seeds may start the search.
    postures = postures[np.isin(origin, seeds[np.arange(len(seeds)) % 3 != 2])]
    rng = np.random.default_rng(40911)
    strata = [np.flatnonzero(train & fell), np.flatnonzero(train & ~fell)]

    def batch(size):
        picks = [rng.choice(strata[0], size // 3, replace=False), rng.choice(strata[1], size - size // 3, replace=False)]
        weight = np.concatenate([np.full(len(p), len(s) / len(p)) for p, s in zip(picks, strata)])
        order = rng.permutation(size)
        return np.concatenate(picks)[order], weight[order]

    history = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(path, drive)) as pool:
        reference = evaluate(pool, [None], np.arange(0, len(seed), 9))[0]
        np.testing.assert_array_equal(reference[:, 0], fell[::9])
        np.testing.assert_array_equal(reference[:, 2], before["goal"][::9])
        print("turning reference reproduced", flush=True)
        indices, weight = batch(96)
        starts = [np.r_[posture, np.zeros(N), 20, 10, kept] for posture in postures for kept in (1., .3)]
        first = cost(evaluate(pool, starts, indices), weight)
        order = np.argsort(first)[:6]
        indices, weight = batch(384)
        second = cost(evaluate(pool, [starts[i] for i in order], indices), weight)
        mean = starts[order[second.argmin()]].copy()
        print("screen", np.round(second, 3).tolist(), "start kept", mean[-1], flush=True)
        spread, candidates = SPREAD.copy(), [mean.copy()]
        for generation in range(GENERATIONS):
            indices, weight = batch(BATCH)
            population = np.clip(mean + spread * rng.standard_normal((POPULATION, len(mean))), LOW, HIGH)
            population[0] = mean
            results = evaluate(pool, population, indices)
            values = cost(results, weight)
            best = population[np.argsort(values)[:ELITE]]
            history.append({"generation": generation, "mean_cost": float(values[0]), "best_cost": float(values.min()), **describe(results[0], weight)})
            print(json.dumps(history[-1]), flush=True)
            mean = .3 * mean + .7 * best.mean(axis=0)
            spread = np.maximum(.3 * spread + .7 * best.std(axis=0), FLOOR)
            candidates.append(mean.copy())
        finalists = [candidates[0], *candidates[-6:]]
        validation = np.flatnonzero(~train)
        results = evaluate(pool, finalists, validation)
        values = cost(results, np.ones(len(validation)))
    pick = int(values.argmin())
    report = {
        "parameters": finalists[pick].tolist(), "drive": drive, "history": history, "picked_finalist": pick,
        "validation": {"trials": len(validation), "finalists": [describe(r) for r in results],
                       "current_regrasp": {"fall_pct": 100 * float(before["current_fell"][validation].mean()),
                                           "goal_pct": 100 * float(before["current_goal"][validation].mean())},
                       "continue": {"fall_pct": 100 * float(fell[validation].mean()), "goal_pct": 100 * float(before["goal"][validation].mean())}},
        "schedule": dict(zip(("hold_frames", "release_frames", "posture_kept"), finalists[pick][3 * N:].tolist())),
    }
    write_json(args.output / args.name, report)
    print(json.dumps({key: report[key] for key in ("validation", "schedule", "picked_finalist")}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "tune"))
    parser.add_argument("--data", type=Path, default=Path("runs/light-touch-confirmation-v1"))
    parser.add_argument("--search", type=Path, default=Path("results/recovery-ceiling-v1"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/catch-resume-v1"))
    parser.add_argument("--name", default="tuned.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else tune)(args)


if __name__ == "__main__":
    main()
