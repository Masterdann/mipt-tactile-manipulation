"""Does the frozen catch-and-resume maneuver need an alarm, and which part of it does the work?

The maneuver starts at the dv alarm, when turning begins (frame 15) or at a fixed frame 21. Both fixed starts precede any force.
Frame 21 was chosen on already used seeds, where starting at frame 15 was too early.
Its two parts, the finger posture and the multi-finger yaw correction, are also tested on their own.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure

from record_rollout import PULSE_START_STEP
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, evaluation_start, matched_reset,
    read_json, run_episode, sensor_groups, write_json, write_rows,
)
from run_catch_resume_confirmation import CatchController, falls_later
from run_closed_loop import compute_outcomes
from run_touch_loop_pilot import BOOT_SEED, PROFILES, RAMPS, PilotController, TouchEnsemble
from tune_catch_resume import N


SEEDS = tuple(range(11500, 11884))
TURN_FRAME, CLOCK_FRAME = PULSE_START_STEP, 21
# arm: (start of the maneuver, as a trigger or a fixed frame; part of the maneuver)
ARMS = {"continue": ("continue", None), "dv_full": ("dv", "full"), "turn_full": (TURN_FRAME, "full"), "clock_full": (CLOCK_FRAME, "full"),
        "dv_yaw": ("dv", "yaw"), "clock_yaw": (CLOCK_FRAME, "yaw"), "clock_posture": (CLOCK_FRAME, "posture")}
BOOTS, LEVEL, FALL_MARGIN_PP, GOAL_MARGIN_PP = 20000, 1 - .05 / 3, 1., 2.
PRIMARY = {"no_alarm_falls": ("dropped", "clock_full", "dv_full"), "no_alarm_goals": ("goal_reached", "clock_full", "dv_full"),
           "posture_prevents_falls": ("dropped", "clock_full", "clock_yaw")}
PAIRS = (("dv_full", "continue"), ("turn_full", "continue"), ("turn_full", "clock_full"), ("clock_full", "continue"), ("clock_full", "dv_full"), ("clock_yaw", "continue"),
         ("dv_yaw", "continue"), ("clock_yaw", "dv_yaw"), ("clock_posture", "continue"), ("clock_full", "clock_yaw"),
         ("clock_full", "clock_posture"), ("dv_full", "dv_yaw"))
METRICS = ("dropped", "dropped_with_extra_second", "goal_reached")


def split_maneuver(theta):
    """Return the whole maneuver, only its yaw correction and only its posture."""
    yaw, posture = theta.copy(), theta.copy()
    yaw[:2 * N] = 0
    posture[2 * N:3 * N] = 0
    return {"full": theta, "yaw": yaw, "posture": posture}


def run_shard(source, detectors, model, parts, job):
    friction, seeds = job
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
            assert start > CLOCK_FRAME
            for case, profile in PROFILES.items():
                reference = None
                for arm, (trigger, part) in ARMS.items():
                    fixed = trigger if isinstance(trigger, int) else None
                    common = dict(arm=trigger if fixed is None else "yoked", ensemble=ensemble, detectors=detectors, scheduled=fixed, **settings)
                    controller = partial(CatchController, theta=parts[part], **common) if part else partial(PilotController, **common)
                    run, agent, yaw = run_episode(env, seed, hold, "feedback", drive, groups, actuators, start,
                                                  Pulse(DIRECTION, 0., len(profile)), controller=controller,
                                                  reset_scene=reset, pulse_profile_n=profile)
                    alarms = np.flatnonzero(agent.alarms)
                    alarm = int(alarms[0]) if len(alarms) and part else None
                    reference = run if reference is None else reference
                    cut = STEPS if alarm is None else alarm
                    np.testing.assert_array_equal(run.states[:cut + 1], reference.states[:cut + 1])
                    if fixed is not None:
                        assert alarm == fixed
                    outcome, _ = compute_outcomes(run, start, yaw=yaw)
                    rows.append({
                        "seed": seed, "friction": friction, "profile": case, "arm": arm, "pulse_start": start, "start_frame": alarm,
                        "dropped": outcome["dropped"],
                        "dropped_with_extra_second": outcome["dropped"] or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m),
                        "goal_reached": outcome["goal_reached"], "final_yaw_error_deg": outcome["final_yaw_error_deg"],
                    })
    finally:
        env.close()
    return rows


def summarize(rows, seeds):
    sample = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(BOOTS, len(seeds)))
    index = {seed: i for i, seed in enumerate(seeds)}

    def block(selected):
        table = {(row["seed"], row["friction"], row["profile"], row["arm"]): row for row in selected}
        keys = sorted({key[:3] for key in table})
        cluster = np.array([index[key[0]] for key in keys])
        values = {(metric, arm): np.array([float(table[(*key, arm)][metric]) for key in keys]) for metric in METRICS for arm in ARMS}

        def compare(metric, test, ref, level=.95):
            delta = values[metric, test] - values[metric, ref]
            means = np.bincount(cluster, weights=delta, minlength=len(seeds))[sample].sum(axis=1) / len(keys)
            return {"delta_pp": 100 * float(delta.mean()), "level": level, "gained": int((delta > 0).sum()), "lost": int((delta < 0).sum()),
                    "interval_pp": (100 * np.quantile(means, [(1 - level) / 2, (1 + level) / 2])).tolist()}

        return {"arms": {arm: {"trials": len(keys), **{metric: int(values[metric, arm].sum()) for metric in METRICS}} for arm in ARMS},
                "primary": {name: compare(*spec, LEVEL) for name, spec in PRIMARY.items()},
                "contrasts": {f"{a}_minus_{b}": {metric: compare(metric, a, b) for metric in METRICS} for a, b in PAIRS}}

    ramps = block([row for row in rows if row["profile"] in RAMPS])
    primary = ramps["primary"]
    return {"both_ramps": ramps, "confirmed": {
        "no_alarm_falls": primary["no_alarm_falls"]["interval_pp"][1] < FALL_MARGIN_PP,
        "no_alarm_goals": primary["no_alarm_goals"]["interval_pp"][0] > -GOAL_MARGIN_PP,
        "posture_prevents_falls": primary["posture_prevents_falls"]["interval_pp"][1] < 0},
        "by_profile": {case: block([row for row in rows if row["profile"] == case]) for case in PROFILES},
        "by_friction": {f"{mu:.2f}": block([r for r in rows if r["profile"] in RAMPS and r["friction"] == mu])["arms"] for mu in FRICTIONS}}


def plot(output, summary):
    names = ("Continuar", "Completa\ncon Δv", "Completa\nal girar", "Completa\npaso 21", "Solo ángulo\ncon Δv", "Solo ángulo\npaso 21", "Solo postura\npaso 21")
    arms = summary["both_ramps"]["arms"]
    colors = ["#94a3b8"] + ["#0f766e"] * 3 + ["#94a3b8"] * 3
    fig = Figure(figsize=(13, 4), layout="constrained")
    for ax, (metric, title) in zip(fig.subplots(1, 2), (("dropped", "Caídas"), ("goal_reached", "Giros exitosos"))):
        ax.bar_label(ax.bar(names, [arms[arm][metric] for arm in ARMS], color=colors))
        ax.set_title(f"{title} de {arms['continue']['trials']}")
        ax.tick_params(axis="x", labelsize=8)
        ax.margins(y=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-and-goals.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/always-on-confirmation-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    seeds = list(args.seeds or SEEDS)
    model = args.pilot / "touch_ensemble.npz"
    detectors = read_json(args.pilot / "frozen-before-pilot.json")["detectors"]
    parts = split_maneuver(np.array(read_json(args.maneuver)["parameters"]))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "seeds": seeds, "frictions": FRICTIONS, "profiles_n": PROFILES, "arms": ARMS, "clock_frame_choice": "Fewest falls among fixed starts before any force, 64 used seeds (11116-11179)",
        "maneuver_sha256": hashlib.sha256(args.maneuver.read_bytes()).hexdigest(), "maneuver_retuned": False,
        "primary": PRIMARY, "population": "Both ramps, three frictions", "interval_level": LEVEL,
        "rules": {"no_alarm_falls": f"Upper bound of clock_full minus dv_full below +{FALL_MARGIN_PP} points",
                  "no_alarm_goals": f"Lower bound of clock_full minus dv_full above -{GOAL_MARGIN_PP} points",
                  "posture_prevents_falls": "Interval of clock_full minus clock_yaw below zero"},
        "decision": "The alarm is unnecessary in this task only if both no_alarm rules pass",
        "stopping": "One run, no interim look",
    })
    jobs = [(mu, seeds[i:i + 8]) for i in range(0, len(seeds), 8) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for block in pool.map(partial(run_shard, args.source, detectors, model, parts), jobs) for row in block]
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(PROFILES) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary)
    print(json.dumps({"confirmed": summary["confirmed"], "arms": summary["both_ramps"]["arms"], "primary": summary["both_ramps"]["primary"],
                      "control": summary["by_profile"]["control"]["arms"]}, indent=1))


if __name__ == "__main__":
    main()
