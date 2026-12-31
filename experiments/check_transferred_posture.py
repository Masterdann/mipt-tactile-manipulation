"""Apply the single postures found by search_recovery_ceiling.py to every ramp trial, including those that never fell.

Each posture is used only on the half of the seeds that did not choose it. The hand holds it from the dv alarm on.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from record_rollout import PULSE_START_STEP, STABLE_SAMPLES
from run_alarm_intervention import FRICTIONS, STEPS, read_json, write_json, write_rows
from run_closed_loop import BOOTSTRAP_SEED, DROP_DEPTH_M, TARGET_DEG, TARGET_TOLERANCE_DEG
from run_pause_regrasp import PalmYaw
from run_touch_loop_pilot import PROFILES, RAMPS
from search_recovery_ceiling import Case, load_cases, open_env


def load_trials(folder):
    with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = {(r["seed"], r["friction"], r["profile"], r["arm"]): r for r in csv.DictReader(file)}
    trials = []
    for path in sorted(folder.glob("traces-*.npz")):
        with np.load(path) as block:
            actions, heights = block["actions"], block["cube_above_palm_m"]
            for i, key in enumerate(zip(block["seed"], block["friction"], block["profile"], block["arm"])):
                if key[3] != "continue" or key[2] not in RAMPS:
                    continue
                own, dv = rows[key], rows[(*key[:3], "dv")]
                trials.append({"seed": int(key[0]), "friction": float(key[1]), "profile": str(key[2]),
                               "pulse_start": int(own["pulse_start"]), "alarm": int(dv["alarm_frame"]) if dv["alarm_frame"] else None,
                               "actions": actions[i], "heights": heights[i],
                               **{f"{name}_{arm}": rows[(*key[:3], arm)][column] == "True" for arm in ("continue", "dv", "light_touch")
                                  for name, column in (("fell", "dropped"), ("goal", "goal_reached"))}})
    return trials


def run_block(trials):
    env, reset = open_env(trials[0]["friction"])
    results = []
    try:
        for item in trials:
            row = {key: value for key, value in item.items() if key not in ("actions", "heights", "posture")}
            frame = PULSE_START_STEP
            case = Case(env, reset, item["seed"], PROFILES[item["profile"]], item["pulse_start"], item["actions"], item["heights"], frame)
            quats = lambda: (case.data.xquat[case.palm].copy(), case.data.xquat[case.cube].copy())

            def outcome(actions):
                mujoco.mj_setState(case.model, case.data, case.state, case.kind)
                mujoco.mj_forward(case.model, case.data)
                reference = PalmYaw(*quats())
                mujoco.mj_setState(case.model, case.data, case.state, case.kind)
                heights, yaws = [], []
                for index in range(frame, STEPS):
                    case.step(actions[index - frame], case.force[index])
                    heights.append(case.height())
                    yaws.append(reference(*quats()))
                low = np.convolve(np.array(heights) <= -DROP_DEPTH_M, np.ones(STABLE_SAMPLES), "valid")
                error = np.abs((np.array(yaws[-STABLE_SAMPLES:]) - TARGET_DEG + 180) % 360 - 180)
                fell = bool(low.max() == STABLE_SAMPLES)
                return fell, bool((error <= TARGET_TOLERANCE_DEG).all() and not fell), float(error[-1])

            actions = item["actions"][frame:].copy()
            row["replayed_fell"], row["replayed_goal"], _ = outcome(actions)
            if item["alarm"] is not None:
                alarm = item["alarm"]
                held = item["actions"][alarm]
                stages = np.clip(held + item["posture"].reshape(2, 20), -1, 1).astype(np.float32)
                actions[alarm - frame:alarm - frame + 6] = stages[0]
                actions[alarm - frame + 6:] = stages[1]
            row["fell_posture"], row["goal_posture"], row["yaw_error_posture_deg"] = outcome(actions)
            results.append(row)
    finally:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/light-touch-confirmation-v1"))
    parser.add_argument("--search", type=Path, default=Path("runs/recovery-ceiling-v1"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    picks = read_json(args.search / "summary.json")["single_posture_transfer"]["picks"]
    with np.load(args.search / "solutions.npz") as saved:
        postures = [saved["offsets"][saved["transfer_rows"][pick]] for pick in picks]
    chosen_on_first = set(np.unique([item["seed"] for item in load_cases(args.data)])[::2].tolist())
    trials = load_trials(args.data)
    for item in trials:
        # picks[0] was chosen on the first half, so the first half receives picks[1].
        item["posture"] = postures[1 if item["seed"] in chosen_on_first else 0]
    blocks = []
    for friction in FRICTIONS:
        own = [item for item in trials if item["friction"] == friction]
        blocks += [own[i:i + 48] for i in range(0, len(own), 48)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for block in pool.map(run_block, blocks) for row in block]
    assert all(row["replayed_fell"] == row["fell_continue"] and row["replayed_goal"] == row["goal_continue"] for row in rows)
    write_rows(args.search / "posture-check.csv", rows)
    seeds = sorted({row["seed"] for row in rows})
    cluster = np.array([seeds.index(row["seed"]) for row in rows])
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(5000, len(seeds)))
    value = lambda key: np.array([float(row[key]) for row in rows])
    summary = {"trials": len(rows), "arms": {arm: {"falls": int(value(f"fell_{arm}").sum()), "goals": int(value(f"goal_{arm}").sum())}
                                               for arm in ("continue", "dv", "light_touch", "posture")}}
    for ref in ("continue", "dv"):
        delta = value("fell_posture") - value(f"fell_{ref}")
        means = np.bincount(cluster, weights=delta, minlength=len(seeds))[sample].sum(axis=1) / len(rows)
        summary[f"posture_vs_{ref}"] = {"avoided": int((delta < 0).sum()), "new": int((delta > 0).sum()),
                                        "delta_pp": 100 * float(delta.mean()), "ci_95_pp": (100 * np.quantile(means, [.025, .975])).tolist()}
    summary["by_profile"] = {case: {arm: sum(row[f"fell_{arm}"] for row in rows if row["profile"] == case)
                                    for arm in ("continue", "dv", "posture")} for case in RAMPS}
    write_json(args.search / "posture-check.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
