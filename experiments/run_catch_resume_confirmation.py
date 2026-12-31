"""Test the frozen catch-and-resume maneuver on new seeds, triggered by dv, by touch and at another seed's touch frame."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import torch
from matplotlib.figure import Figure

from record_rollout import STABLE_SAMPLES, TOUCH_CHANNELS
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, evaluation_start, matched_reset,
    read_json, run_episode, sensor_groups, write_json, write_rows,
)
from run_closed_loop import DROP_DEPTH_M, compute_outcomes
from run_touch_loop_pilot import BOOT_SEED, PROFILES, RAMPS, PilotController, TouchEnsemble, yoked_schedule
from search_recovery_ceiling import EXTRA
from tune_catch_resume import FINGERS, correction


SEEDS = tuple(range(11100, 11484))
# arm: (alarm source, uses the new maneuver)
ARMS = {"continue": ("continue", False), "dv": ("dv", False), "dv_catch": ("dv", True),
        "touch_catch": ("touch", True), "yoked_catch": ("yoked", True)}
BOOTS, LEVEL, GOAL_MARGIN_PP = 20000, 1 - .05 / 3, 2.
PRIMARY = {
    "fewer_falls": ("dropped", "dv_catch", "dv"), "keeps_turning": ("goal_reached", "dv_catch", "dv"),
    "touch_information": ("dropped", "touch_catch", "yoked_catch"),
}


class CatchController(PilotController):
    """Turn as usual and add the tuned finger correction after the alarm. Runs with the feedback method, so it never pauses."""

    def __init__(self, *args, theta, **kwargs):
        super().__init__(*args, **kwargs)
        self.theta = theta

    def __call__(self, tactile, action):
        frame = len(self.modes)
        action = super().__call__(tactile, action)
        alarms = np.flatnonzero(self.alarms)
        if len(alarms):
            action[FINGERS] = np.clip(action[FINGERS] + correction(self.theta, frame - alarms[0], self.yaws[-1]), -1, 1)
        return action


def falls_later(env, agent, hold, heights):
    """Keep running the same controller for one more second and report any sustained fall."""
    raw = env.unwrapped
    model, data = raw.model, raw.data
    cube, palm = model.body("object").id, model.body("robot0:palm").id
    recent = [height <= -DROP_DEPTH_M for height in heights[-STABLE_SAMPLES + 1:]]
    for _ in range(EXTRA):
        action = agent(raw._get_obs()["observation"][-TOUCH_CHANNELS:], hold.copy())
        raw._set_action(action)
        mujoco.mj_step(model, data, nstep=raw.n_substeps)
        recent = [*recent[-STABLE_SAMPLES + 1:], data.xpos[cube, 2] - data.xpos[palm, 2] <= -DROP_DEPTH_M]
        if len(recent) == STABLE_SAMPLES and all(recent):
            return True
    return False


def run_shard(source, detectors, model, theta, job):
    friction, seeds, arms, schedule = job
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    prior, ensemble = read_json(source / "protocol.json"), TouchEnsemble(model)
    settings, drive = controller_from(prior).keywords, Drive(**prior["drive"])
    env = gym.make(ENV_ID)
    rows = []
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, friction)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        for seed in seeds:
            start = evaluation_start(seed)
            for case, profile in PROFILES.items():
                reference = None
                for arm in arms:
                    trigger, catch = ARMS[arm]
                    common = dict(arm=trigger, ensemble=ensemble, detectors=detectors,
                                  scheduled=(schedule or {}).get((seed, case)), **settings)
                    controller = partial(CatchController, theta=theta, **common) if catch else partial(PilotController, **common)
                    method = "regrasp" if arm == "dv" else "feedback"
                    run, agent, yaw = run_episode(env, seed, hold, method, drive, groups, actuators, start,
                                                  Pulse(DIRECTION, 0., len(profile)), controller=controller,
                                                  reset_scene=reset, pulse_profile_n=profile)
                    alarms = np.flatnonzero(agent.alarms)
                    alarm = int(alarms[0]) if len(alarms) else None
                    reference = run if reference is None else reference
                    if trigger != "continue" and "continue" in arms:
                        cut = STEPS if alarm is None else alarm
                        np.testing.assert_array_equal(run.states[:cut + 1], reference.states[:cut + 1])
                    outcome, _ = compute_outcomes(run, start, yaw=yaw)
                    rows.append({
                        "seed": seed, "friction": friction, "profile": case, "arm": arm, "pulse_start": start,
                        "alarm_frame": alarm if arm != "continue" else None, "dropped": outcome["dropped"],
                        "dropped_with_extra_second": outcome["dropped"] or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m),
                        "goal_reached": outcome["goal_reached"], "final_yaw_error_deg": outcome["final_yaw_error_deg"],
                    })
    finally:
        env.close()
    return rows


def summarize(rows, seeds):
    sample = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(BOOTS, len(seeds)))
    index = {seed: i for i, seed in enumerate(seeds)}
    metrics = ("dropped", "dropped_with_extra_second", "goal_reached")

    def block(selected):
        keys = sorted({(row["seed"], row["friction"], row["profile"]) for row in selected})
        place = {key: i for i, key in enumerate(keys)}
        values = {(metric, arm): np.zeros(len(keys)) for metric in metrics for arm in ARMS}
        for row in selected:
            for metric in metrics:
                values[metric, row["arm"]][place[row["seed"], row["friction"], row["profile"]]] = row[metric]
        cluster = np.array([index[key[0]] for key in keys])

        def compare(metric, test, ref, level=.95):
            delta = values[metric, test] - values[metric, ref]
            means = np.bincount(cluster, weights=delta, minlength=len(seeds))[sample].sum(axis=1) / len(keys)
            return {"delta_pp": 100 * float(delta.mean()), "level": level, "gained": int((delta > 0).sum()), "lost": int((delta < 0).sum()),
                    "interval_pp": (100 * np.quantile(means, [(1 - level) / 2, (1 + level) / 2])).tolist()}

        arms = {arm: {"trials": len(keys), **{metric: int(values[metric, arm].sum()) for metric in metrics},
                      "alarms": sum(row["alarm_frame"] is not None for row in selected if row["arm"] == arm)} for arm in ARMS}
        pairs = [("dv_catch", "dv"), ("dv_catch", "continue"), ("touch_catch", "continue"), ("touch_catch", "dv"),
                 ("touch_catch", "dv_catch"), ("touch_catch", "yoked_catch"), ("yoked_catch", "continue")]
        return {"arms": arms, "primary": {name: compare(*spec, LEVEL) for name, spec in PRIMARY.items()},
                "contrasts": {f"{a}_minus_{b}": {metric: compare(metric, a, b) for metric in metrics} for a, b in pairs}}

    ramps = block([row for row in rows if row["profile"] in RAMPS])
    primary = ramps["primary"]
    return {"both_ramps": ramps, "confirmed": {
        "fewer_falls": primary["fewer_falls"]["interval_pp"][1] < 0,
        "keeps_turning": primary["keeps_turning"]["interval_pp"][0] > -GOAL_MARGIN_PP,
        "touch_information": primary["touch_information"]["interval_pp"][1] < 0},
        "by_profile": {case: block([row for row in rows if row["profile"] == case]) for case in PROFILES},
        "by_friction": {f"{mu:.2f}": block([r for r in rows if r["profile"] in RAMPS and r["friction"] == mu])["arms"] for mu in FRICTIONS}}


def plot(output, summary):
    names = ("Continuar", "Reajuste\nactual (Δv)", "Acoger y\nseguir (Δv)", "Acoger y\nseguir (tacto)", "Acoger y seguir\n(momento ajeno)")
    arms = summary["both_ramps"]["arms"]
    fig = Figure(figsize=(11, 4), layout="constrained")
    for ax, (metric, title) in zip(fig.subplots(1, 2), (("dropped", "Caídas"), ("goal_reached", "Giros exitosos"))):
        ax.bar_label(ax.bar(names, [arms[arm][metric] for arm in ARMS], color=["#94a3b8"] * 2 + ["#0f766e"] * 2 + ["#94a3b8"]))
        ax.set_title(f"{title} de {arms['continue']['trials']}")
        ax.tick_params(axis="x", labelsize=8)
        ax.margins(y=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-and-goals.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("runs/catch-resume-v1/tuned.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/catch-resume-confirmation-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Development seeds, for checks only")
    args = parser.parse_args()
    seeds = list(args.seeds or SEEDS)
    model = args.pilot / "touch_ensemble.npz"
    detectors = read_json(args.pilot / "frozen-before-pilot.json")["detectors"]
    theta = np.array(read_json(args.maneuver)["parameters"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "seeds": seeds, "frictions": FRICTIONS, "profiles_n": PROFILES, "arms": ARMS,
        "maneuver_sha256": hashlib.sha256(args.maneuver.read_bytes()).hexdigest(), "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "primary": PRIMARY, "population": "Both ramps, three frictions", "interval_level": LEVEL,
        "rules": {"fewer_falls": "Interval of dv_catch minus dv below zero",
                  "keeps_turning": f"Lower bound of dv_catch minus dv above -{GOAL_MARGIN_PP} points",
                  "touch_information": "Interval of touch_catch minus yoked_catch below zero"},
        "late_falls": f"Every arm runs {EXTRA} more frames to detect falls that were only delayed", "stopping": "One run, no interim look",
    })
    shard = partial(run_shard, args.source, detectors, model, theta)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for arms in (tuple(arm for arm in ARMS if arm != "yoked_catch"), ("yoked_catch",)):
            schedule = {}
            if arms == ("yoked_catch",):
                schedule = yoked_schedule([{**row, "arm": "touch"} for row in rows if row["arm"] == "touch_catch"], seeds)
            jobs = [(mu, seeds[i:i + 16], arms, schedule.get(mu)) for i in range(0, len(seeds), 16) for mu in FRICTIONS]
            for block in pool.map(shard, jobs):
                rows.extend(block)
            print(f"{', '.join(arms)} done", flush=True)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(PROFILES) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary)
    print(json.dumps({"confirmed": summary["confirmed"], "arms": summary["both_ramps"]["arms"], "primary": summary["both_ramps"]["primary"]}, indent=1))


if __name__ == "__main__":
    main()
