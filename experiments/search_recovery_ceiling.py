"""Search, with hindsight, for hand actions that keep the cube in falls that no tested arm avoided.

Each case restores the exact simulator state and optimizes a two-stage finger posture with the cross-entropy method.
A found action shows that the fall was avoidable. A failed search does not show that it was unavoidable.
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from evaluate_reserved_friction import matched_reset
from record_rollout import CONTACT_GROUPS, ENV_ID, STABLE_SAMPLES, cube_contact_forces
from run_alarm_intervention import DIRECTION, FRICTIONS, STEPS, write_json, write_rows
from run_closed_loop import DROP_DEPTH_M
from run_touch_loop_pilot import PROFILES, RAMPS


ARMS = ("continue", "light_grip", "touch", "light_touch", "dv")
SETTINGS = {"fingers_at_alarm": ("alarm", False), "fingers_at_force_start": ("force", False),
            "fingers_and_wrist_at_alarm": ("alarm", True)}
WRIST = 2                      # The first two actuators move the wrist.
FIRST_STAGE = 6                # Frames before the second posture.
EXTRA = 25                     # One more second, so that a late fall does not count as a rescue.
POPULATION, ELITE, ITERATIONS, SPREAD = 48, 8, 10, .35
ENOUGH, FINALISTS, SCREEN, CHECKS = 12, 6, 10, 20
FORCE_ERROR, ACTION_NOISE = .10, .02
ROBUST = .8


class Case:
    """Replay one archived trial to a frame and branch from its saved state."""

    def __init__(self, env, reset, seed, profile, pulse_start, actions, heights, frame):
        raw = env.unwrapped
        self.raw, self.model, self.data, self.frame = raw, raw.model, raw.data, frame
        self.cube, self.palm = self.model.body("object").id, self.model.body("robot0:palm").id
        self.actions = actions
        self.force = np.zeros(STEPS + EXTRA)
        self.force[pulse_start:pulse_start + len(profile)] = profile
        reset(env, seed)
        for step in range(frame):
            self.step(actions[step], self.force[step])
            assert abs(self.height() - heights[step + 1]) < 1e-6
        self.kind = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(self.model, self.kind))
        mujoco.mj_getState(self.model, self.data, self.state, self.kind)
        # Branching from the saved state must reproduce the archived fall.
        replay = self.rollout(actions[frame:], stop=False)[1]
        np.testing.assert_allclose(replay[:STEPS - frame], heights[frame + 1:], rtol=0, atol=1e-6)

    def height(self):
        return self.data.xpos[self.cube, 2] - self.data.xpos[self.palm, 2]

    def step(self, action, force):
        self.raw._set_action(action)
        self.data.xfrc_applied[self.cube, :3] = force * np.asarray(DIRECTION)
        mujoco.mj_step(self.model, self.data, nstep=self.raw.n_substeps)
        self.data.xfrc_applied[self.cube, :3] = 0

    def rollout(self, actions, *, force_scale=1., stop=True):
        """Return the cost and heights. A cost below one means that the cube never fell."""
        mujoco.mj_setState(self.model, self.data, self.state, self.kind)
        heights, low = [], 0
        for index in range(STEPS + EXTRA - self.frame):
            self.step(actions[min(index, len(actions) - 1)], force_scale * self.force[self.frame + index])
            heights.append(self.height())
            low = low + 1 if heights[-1] <= -DROP_DEPTH_M else 0
            if low == STABLE_SAMPLES and stop:
                return 2 - index / (STEPS + EXTRA), heights
        fell = np.convolve(np.asarray(heights) <= -DROP_DEPTH_M, np.ones(STABLE_SAMPLES), "valid").max() == STABLE_SAMPLES
        if fell:
            return 2., heights
        return float(np.clip(np.mean(np.maximum(-np.asarray(heights), 0)) / .1, 0, .99)), heights

    def posture(self, delta):
        """Offsets on the action held at the branch frame, for the first and the second stage."""
        held = self.actions[self.frame]
        stages = np.clip(held + delta.reshape(2, -1), -1, 1).astype(np.float32)
        length = STEPS + EXTRA - self.frame
        return np.concatenate([np.repeat(stages[:1], FIRST_STAGE, axis=0), np.repeat(stages[1:], length - FIRST_STAGE, axis=0)])

    def survival(self, actions, rng, repeats):
        kept = 0
        for _ in range(repeats):
            noisy = np.resize(actions, actions.shape) + rng.normal(0, ACTION_NOISE, actions.shape)
            cost, _ = self.rollout(np.clip(noisy, -1, 1), force_scale=rng.uniform(1 - FORCE_ERROR, 1 + FORCE_ERROR))
            kept += cost < 1
        return kept / repeats

    def held_by_hand(self, actions, groups):
        self.rollout(actions)
        forces = cube_contact_forces(self.model, self.data, self.cube, groups)
        speed = float(np.linalg.norm(self.data.cvel[self.cube, 3:]))
        return int(np.count_nonzero(forces[:-1] >= .05)), bool(forces[-1] >= .05), speed


def search(case, rng, wrist):
    free = np.ones(2 * 20, dtype=bool)
    if not wrist:
        free.reshape(2, 20)[:, :WRIST] = False
    mean, spread = np.zeros(free.sum()), np.full(free.sum(), SPREAD)
    found, evaluated = [], 0
    for _ in range(ITERATIONS):
        batch = np.clip(mean + spread * rng.standard_normal((POPULATION, free.sum())), -2, 2)
        costs = []
        for values in batch:
            delta = np.zeros(40)
            delta[free] = values
            cost, _ = case.rollout(case.posture(delta))
            costs.append(cost)
            if cost < 1:
                found.append((cost, delta))
        evaluated += POPULATION
        if len(found) >= ENOUGH:
            break
        best = batch[np.argsort(costs)[:ELITE]]
        mean, spread = .2 * mean + .8 * best.mean(axis=0), np.maximum(.2 * spread + .8 * best.std(axis=0), .08)
    return sorted(found, key=lambda item: item[0]), evaluated


def load_cases(folder):
    """Falls that happened in every arm, with their archived continue trajectory."""
    with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["profile"] in RAMPS]
    table = {}
    for row in rows:
        table.setdefault((row["seed"], row["friction"], row["profile"]), {})[row["arm"]] = row
    wanted = {key: arms for key, arms in table.items() if all(arms[arm]["dropped"] == "True" for arm in ARMS)}
    cases = []
    for path in sorted(folder.glob("traces-*.npz")):
        with np.load(path) as block:
            keys = list(zip(block["seed"], block["friction"], block["profile"], block["arm"]))
            actions, heights = block["actions"], block["cube_above_palm_m"]
            for i, (seed, friction, profile, arm) in enumerate(keys):
                if arm == "continue" and (seed, friction, profile) in wanted:
                    arms = wanted[seed, friction, profile]
                    cases.append({"seed": int(seed), "friction": float(friction), "profile": str(profile),
                                  "pulse_start": int(arms["continue"]["pulse_start"]), "alarm": int(arms["dv"]["alarm_frame"]),
                                  "drop": int(arms["continue"]["first_drop_frame"]),
                                  "actions": actions[i], "heights": heights[i]})
    assert len(cases) == len(wanted)
    return cases


def open_env(friction):
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    env.reset(seed=0)
    return env, matched_reset(env.unwrapped.model, friction)


def build(env, reset, item, when):
    frame = item["alarm"] if when == "alarm" else item["pulse_start"]
    return Case(env, reset, item["seed"], PROFILES[item["profile"]], item["pulse_start"], item["actions"], item["heights"], frame)


def solve(job):
    item, setting = job
    when, wrist = SETTINGS[setting]
    env, reset = open_env(item["friction"])
    try:
        case = build(env, reset, item, when)
        names = {prefix: i for i, prefix in enumerate(CONTACT_GROUPS)}
        groups = {}
        for body in range(case.model.nbody):
            robot, _, name = case.model.body(body).name.partition(":")
            if robot == "robot0" and name[:2] in names:
                groups[body] = names[name[:2]]
        entropy = [item["seed"], round(100 * item["friction"]), list(PROFILES).index(item["profile"]), list(SETTINGS).index(setting)]
        rng = np.random.default_rng(entropy)
        found, evaluated = search(case, rng, wrist)
        row = {key: item[key] for key in ("seed", "friction", "profile", "pulse_start", "alarm", "drop")}
        row.update(setting=setting, frames_to_fall=item["drop"] - case.frame, evaluated=evaluated, solutions=len(found),
                   nominal_survival=case.survival(case.actions[case.frame:], rng, CHECKS))
        best = np.full(40, np.nan)
        if found:
            screened = [(case.survival(case.posture(delta), rng, SCREEN), delta) for _, delta in found[:FINALISTS]]
            best = max(screened, key=lambda pair: pair[0])[1]
            fingers, palm, speed = case.held_by_hand(case.posture(best), groups)
            row.update(survival=case.survival(case.posture(best), rng, CHECKS), fingers_at_end=fingers, palm_at_end=palm,
                       speed_at_end_m_s=speed, mean_abs_offset=float(np.abs(best[best != 0]).mean()))
        else:
            row.update(survival=0., fingers_at_end=None, palm_at_end=None, speed_at_end_m_s=None, mean_abs_offset=None)
        return row, best
    finally:
        env.close()


def transfer(solutions, item):
    """Which postures found for other cases also keep this cube, applied at its own alarm."""
    env, reset = open_env(item["friction"])
    try:
        case = build(env, reset, item, "alarm")
        return [case.rollout(case.posture(delta))[0] < 1 for delta in solutions]
    finally:
        env.close()


def summarize(rows, matrix, source_seeds, cases):
    def block(selected):
        n = len(selected)
        return {"cases": n, "found": sum(row["solutions"] > 0 for row in selected),
                "robust": sum(row["survival"] >= ROBUST for row in selected),
                "median_frames_to_fall": float(np.median([row["frames_to_fall"] for row in selected])),
                "mean_nominal_survival": float(np.mean([row["nominal_survival"] for row in selected])),
                "end_with_two_fingers_or_palm": sum(bool(row["palm_at_end"]) or (row["fingers_at_end"] or 0) >= 2
                                                    for row in selected if row["survival"] >= ROBUST)}

    report = {}
    for setting in SETTINGS:
        own = [row for row in rows if row["setting"] == setting]
        report[setting] = {"all": block(own), "by_profile": {case: block([r for r in own if r["profile"] == case]) for case in RAMPS},
                           "by_friction": {f"{mu:.2f}": block([r for r in own if r["friction"] == mu]) for mu in FRICTIONS}}
    flags = {}
    for row in rows:
        flags.setdefault((row["seed"], row["friction"], row["profile"]), []).append((row["solutions"] > 0, row["survival"] >= ROBUST))
    report["any_setting"] = {"cases": len(flags), "found": sum(any(f for f, _ in v) for v in flags.values()),
                             "robust": sum(any(r for _, r in v) for v in flags.values())}
    if matrix.size:
        seeds = np.array([item["seed"] for item in cases])
        halves = np.isin(seeds, np.unique(seeds)[::2])
        source = np.isin(source_seeds, np.unique(seeds)[::2])
        kept, picks = 0, []
        for half in (True, False):          # Choose on one half of the seeds, count on the other.
            allowed = np.flatnonzero(source == half)
            pick = allowed[matrix[np.ix_(halves == half, allowed)].mean(axis=0).argmax()]
            kept += int(matrix[halves != half, pick].sum())
            picks.append(int(pick))
        report["single_posture_transfer"] = {"cases": len(cases), "kept_on_held_out_seeds": kept, "postures_tried": matrix.shape[1],
                                             "best_in_hindsight": int(matrix.sum(axis=0).max()), "picks": picks}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/light-touch-confirmation-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/recovery-ceiling-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Only the first cases, to check the search")
    args = parser.parse_args()
    cases = load_cases(args.data)[:args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "cases": len(cases), "selection": "Falls in all five arms of light-touch-confirmation-v1", "settings": SETTINGS,
        "search": {"method": "Cross-entropy over two held postures", "first_stage_frames": FIRST_STAGE, "population": POPULATION,
                   "elite": ELITE, "max_iterations": ITERATIONS, "initial_spread": SPREAD, "stop_after_solutions": ENOUGH},
        "kept": f"No sustained fall until {EXTRA} frames after the usual end of the trial",
        "robust": f"Kept in at least {ROBUST:.0%} of {CHECKS} fresh repeats with force error +-{FORCE_ERROR:.0%} and "
                  f"action noise {ACTION_NOISE}. Finalists are chosen with {SCREEN} separate repeats.",
        "reading": "Hindsight upper bound for a controller. Main figure: robust solutions with fingers only at the dv alarm.",
    })
    rows, best = [], []
    jobs = [(item, setting) for setting in SETTINGS for item in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (row, delta) in enumerate(pool.map(solve, jobs), 1):
            rows.append(row)
            best.append(delta)
            if index % 20 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} searches", flush=True)
        usable = [i for i, row in enumerate(rows) if row["setting"] == "fingers_at_alarm" and row["survival"] >= ROBUST]
        matrix = np.array(list(pool.map(partial(transfer, [best[i] for i in usable]), cases))) if usable else np.empty((0, 0))
    write_rows(args.output / "searches.csv", rows)
    np.savez_compressed(args.output / "solutions.npz", offsets=np.stack(best), transfer=matrix, transfer_rows=np.array(usable))
    summary = summarize(rows, matrix, np.array([rows[i]["seed"] for i in usable]), cases)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
