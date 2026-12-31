"""Test the frozen touch alarm against the corrected coverage criterion and against forces it never saw.

screen: count falls without any maneuver on used seeds, to keep only unseen forces that threaten the grasp.
freeze: write the protocol, rules and hashes before opening the new seeds.
run:    simulate the frozen protocol once. --seeds repeats it on used seeds, for checks only.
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

from collect_gradual_feasibility import GRADUAL, linear_ramp
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, matched_reset, read_json, run_episode,
    sensor_groups, write_json, write_rows,
)
from run_catch_resume_confirmation import CatchController, falls_later
from run_closed_loop import compute_outcomes
from run_touch_alarm_confirmation import NewTouchController
from run_touch_loop_pilot import BOOT_SEED, YOKE_SEED, PilotController, TouchEnsemble
from search_recovery_ceiling import EXTRA
from train_touch_alarm import NOISE_GAIN, NOISE_N, ONSETS, PROFILE_IDS, TOUCH_CHANNELS, VALIDATION_SEEDS, OnlineTouchAlarm, sensor_noise, wide_start


SEEDS = tuple(range(21500, 21884))
SCREEN_SEEDS, MIN_FALL_RATE = VALIDATION_SEEDS[:48], .05
UP, DIAGONAL = tuple(DIRECTION), 2 ** -.5
RAMP = GRADUAL["ramp"]
KNOWN = {"control": (UP, GRADUAL["control"]), "ramp": (UP, RAMP), "ramp20": (UP, GRADUAL["ramp20"])}
DIRECTIONS = {"x+": (1., 0., 0.), "x-": (-1., 0., 0.), "y+": (0., 1., 0.), "y-": (0., -1., 0.),
              "x+up": (DIAGONAL, 0., DIAGONAL), "x-up": (-DIAGONAL, 0., DIAGONAL),
              "y+up": (0., DIAGONAL, DIAGONAL), "y-up": (0., -DIAGONAL, DIAGONAL)}
UNSEEN = {
    "up_abrupt": (UP, (4.,) * 4), "up_half": (UP, tuple(.5 * f for f in RAMP)), "up_strong": (UP, tuple(1.5 * f for f in RAMP)),
    "up_slow": (UP, linear_ramp(30)), "up_wave": (UP, tuple(16 * np.sin(np.pi * (np.arange(12) + .5) / 12) / np.sin(np.pi * (np.arange(12) + .5) / 12).sum())),
    **{f"{name}_{size}": (direction, tuple(scale * f for f in RAMP)) for name, direction in DIRECTIONS.items()
       for size, scale in (("same", 1.), ("strong", 1.5))},
}
ARMS = {"continue": "continue", "dv": "dv", "touch": "new", "yoked": "yoked"}
# Corrected criterion. Only the maximum lead of 5 frames is dropped from the original one.
WINDOW, MIN_LEAD, MIN_COVERAGE, MIN_SEEDS, MIN_RETENTION = 24, 2, .20, 6, .95
# Stricter than the threshold confirmed before, which raised more control alarms than dv on new seeds (95 and 72).
# Both had 14 falls in 768 validation trials.
THRESHOLD = "half_dv"
BOOTS, LEVEL, MARGIN_PP = 20000, 1 - .05 / 4, 1.
# name: (forces, reference arm, limit in points for the upper bound of touch minus reference, in falls)
FALL_RULES = {"known_as_good_as_dv": ("known", "dv", MARGIN_PP), "unseen_better_than_nothing": ("unseen", "continue", 0.),
              "unseen_as_good_as_dv": ("unseen", "dv", MARGIN_PP), "unseen_timing_information": ("unseen", "yoked", 0.)}


def noise_for(seed, friction, force):
    if force in PROFILE_IDS:
        return sensor_noise(seed, friction, force)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), round(100 * friction), 100 + list(UNSEEN).index(force), 31]))
    return rng.standard_normal((2, STEPS + EXTRA, TOUCH_CHANNELS), dtype=np.float32)


def run_shard(source, pilot, network, theta, threshold, forces, job):
    friction, seeds, arms, schedule = job
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    prior, ensemble = read_json(source / "protocol.json"), TouchEnsemble(pilot / "touch_ensemble.npz")
    detectors = read_json(pilot / "frozen-before-pilot.json")["detectors"]
    settings, drive = controller_from(prior).keywords, Drive(**prior["drive"])
    env = gym.make(ENV_ID)
    rows = []
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        alarm_net = OnlineTouchAlarm(network, [groups[digit] for digit in ACTUATORS])
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, friction)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        for seed in seeds:
            start = wide_start(seed)
            for force in forces:
                direction, profile = {**KNOWN, **UNSEEN}[force]
                reference = None
                for arm in arms:
                    trigger = ARMS[arm]
                    common = dict(ensemble=ensemble, detectors=detectors, scheduled=(schedule or {}).get((seed, force)), **settings)
                    if arm == "continue":
                        controller = partial(PilotController, arm="continue", **common)
                    elif arm == "touch":
                        controller = partial(NewTouchController, arm="yoked", theta=theta, alarm=alarm_net, new_threshold=threshold, delay=0,
                                             noise=noise_for(seed, friction, force), **common)
                    else:
                        controller = partial(CatchController, arm=trigger, theta=theta, **common)
                    run, agent, yaw = run_episode(env, seed, hold, "feedback", drive, groups, actuators, start,
                                                  Pulse(direction, 0., len(profile)), controller=controller,
                                                  reset_scene=reset, pulse_profile_n=profile)
                    alarms = np.flatnonzero(agent.alarms)
                    alarm = int(alarms[0]) if len(alarms) and arm != "continue" else None
                    reference = run if reference is None else reference
                    if "continue" in arms:
                        cut = STEPS if alarm is None else alarm
                        np.testing.assert_array_equal(run.states[:cut + 1], reference.states[:cut + 1])
                    outcome, signals = compute_outcomes(run, start, yaw=yaw)
                    losses = np.flatnonzero(signals["support_loss_onset"])
                    rows.append({
                        "seed": seed, "friction": friction, "force": force, "arm": arm, "force_start": start, "alarm_frame": alarm,
                        "fell": outcome["dropped"] or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m),
                        "goal_reached": outcome["goal_reached"], "final_yaw_error_deg": outcome["final_yaw_error_deg"],
                        # Only the trajectory without maneuver says when support would be lost.
                        "loss_frames": " ".join(map(str, losses)) if arm == "continue" else "",
                    })
    finally:
        env.close()
    return rows


def simulate(args, shard, seeds, arms, schedule=None):
    jobs = [(mu, seeds[i:i + 4], arms, schedule and schedule[mu]) for i in range(0, len(seeds), 4) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return [row for block in pool.map(shard, jobs) for row in block]


def yoke(rows, seeds, forces):
    """Give every seed the touch alarm frame of another seed, with the same friction and force."""
    frames = {(row["friction"], row["force"], row["seed"]): row["alarm_frame"] for row in rows if row["arm"] == "touch"}
    order = np.random.default_rng(YOKE_SEED).permutation(seeds).tolist()
    donor = dict(zip(order, order[1:] + order[:1]))
    return {mu: {(seed, force): frames[mu, force, donor[seed]] for seed in seeds for force in forces} for mu in FRICTIONS}


class Bootstrap:
    def __init__(self, seeds):
        self.index = {seed: i for i, seed in enumerate(seeds)}
        self.sample = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(BOOTS, len(seeds)))

    def __call__(self, seeds, delta, level=.95):
        cluster, delta = np.array([self.index[seed] for seed in seeds]), np.asarray(delta, dtype=float)
        total = np.bincount(cluster, weights=delta, minlength=len(self.index))[self.sample].sum(axis=1)
        size = np.bincount(cluster, minlength=len(self.index))[self.sample].sum(axis=1)
        return {"delta_pp": 100 * float(delta.mean()), "level": level, "gained": int((delta > 0).sum()), "lost": int((delta < 0).sum()),
                "interval_pp": (100 * np.quantile(total / size, [(1 - level) / 2, (1 + level) / 2])).tolist()}


def coverage(table, keys, bootstrap, *, max_lead):
    """Alarm quality before support losses. max_lead=5 gives the original criterion and None the corrected one."""
    horizon = WINDOW if max_lead is None else max_lead
    trials = []
    for key in keys:
        nominal, start = table[(*key, "continue")], table[(*key, "continue")]["force_start"]
        losses = np.array([int(frame) for frame in nominal["loss_frames"].split()], dtype=int)
        control = key[2] == "control"
        after = losses[(losses > start) & (losses <= start + WINDOW)]
        target = int(after[0]) if len(after) and not control else None
        item = {"seed": key[0], "control": control, "target": target}
        for arm in ("dv", "touch"):
            alarm = table[(*key, arm)]["alarm_frame"]
            lead = None if alarm is None or target is None else target - alarm
            item[f"{arm}_useful"] = lead is not None and alarm > start and lead >= MIN_LEAD and (max_lead is None or lead <= max_lead)
            item[f"{arm}_control_alarm"] = control and alarm is not None
            item[f"{arm}_without_loss"] = alarm is not None and not ((losses > alarm) & (losses <= alarm + horizon)).any()
        dv = table[(*key, "dv")]["alarm_frame"]
        item["late"] = target is not None and (dv is None or dv >= target)
        trials.append(item)
    total = lambda name, rows=trials: sum(bool(row[name]) for row in rows)
    late, kept = [row for row in trials if row["late"]], [row for row in trials if row["dv_useful"]]
    forced = [row for row in trials if not row["control"]]
    covered = [row for row in late if row["touch_useful"]]
    gain = bootstrap([row["seed"] for row in forced], [row["touch_useful"] - row["dv_useful"] for row in forced])
    result = {"losses": sum(row["target"] is not None for row in trials), "late_losses": len(late), "late_covered": len(covered),
              "coverage": len(covered) / max(len(late), 1), "coverage_seeds": len({row["seed"] for row in covered}),
              "dv_useful": len(kept), "retained": total("touch_useful", kept), "retention": total("touch_useful", kept) / max(len(kept), 1),
              "touch_useful": total("touch_useful"), "net_gain": gain,
              "budgets": {name: {arm: total(f"{arm}_{name}") for arm in ("dv", "touch")} for name in ("control_alarm", "without_loss")}}
    result["checks"] = {
        "coverage": result["coverage"] >= MIN_COVERAGE and result["coverage_seeds"] >= MIN_SEEDS,
        "retention": len(kept) > 0 and result["retention"] >= MIN_RETENTION,
        **{name: counts["touch"] <= counts["dv"] for name, counts in result["budgets"].items()},
        "net_gain": gain["interval_pp"][0] > 0}
    result["passed"] = all(result["checks"].values())
    return result


def summarize(rows, seeds, unseen):
    bootstrap = Bootstrap(seeds)
    table = {(row["seed"], row["friction"], row["force"], row["arm"]): row for row in rows}
    keys = sorted({key[:3] for key in table})
    families = {"known": [key for key in keys if key[2] in ("ramp", "ramp20")], "unseen": [key for key in keys if key[2] in unseen]}

    def count(group, arm):
        chosen = [table[(*key, arm)] for key in group]
        falls = [key for key in group if table[(*key, "continue")]["fell"]]
        return {"trials": len(chosen), "falls": sum(row["fell"] for row in chosen), "goals": sum(row["goal_reached"] for row in chosen),
                "alarms": sum(row["alarm_frame"] is not None for row in chosen),
                "alarms_before_force": sum(row["alarm_frame"] is not None and row["alarm_frame"] <= row["force_start"] for row in chosen),
                "silent_in_nominal_falls": sum(table[(*key, arm)]["alarm_frame"] is None for key in falls)}

    def compare(group, metric, ref, level=.95):
        return bootstrap([key[0] for key in group],
                         [float(table[(*key, "touch")][metric]) - float(table[(*key, ref)][metric]) for key in group], level)

    groups = {**families, **{force: [key for key in keys if key[2] == force] for force in ("control", "ramp", "ramp20", *unseen)}}
    known_and_control = [key for key in keys if key[2] in KNOWN]
    falls = {name: {**compare(families[family], "fell", ref, LEVEL), "limit_pp": limit} for name, (family, ref, limit) in FALL_RULES.items()}
    corrected = coverage(table, known_and_control, bootstrap, max_lead=None)
    return {
        "confirmed": {"corrected_criterion": corrected["passed"],
                      **{name: item["interval_pp"][1] < item["limit_pp"] for name, item in falls.items()}},
        "corrected_criterion": corrected, "original_criterion": coverage(table, known_and_control, bootstrap, max_lead=5),
        "fall_tests": falls, "arms": {name: {arm: count(group, arm) for arm in ARMS} for name, group in groups.items()},
        "touch_minus": {name: {ref: {metric: compare(group, metric, ref) for metric in ("fell", "goal_reached")}
                               for ref in ARMS if ref != "touch"} for name, group in groups.items()},
    }


def plot(output, summary, unseen):
    groups = ("ramp", "ramp20", *unseen)
    fig = Figure(figsize=(max(9, 1.15 * len(groups)), 4.2), layout="constrained")
    ax, x = fig.subplots(), np.arange(len(groups))
    for i, (arm, label, color) in enumerate((("continue", "Sin maniobra", "#cbd5e1"), ("dv", "Δv", "#64748b"), ("touch", "Tacto", "#0f766e"))):
        rates = [100 * summary["arms"][g][arm]["falls"] / summary["arms"][g][arm]["trials"] for g in groups]
        ax.bar_label(ax.bar(x + (i - 1) * .28, rates, .28, label=label, color=color), fmt="%.0f", fontsize=7)
    ax.axvline(1.5, color="#94a3b8", linestyle=":")
    ax.set(ylabel="Caídas (%)", title="Fuerzas conocidas (izquierda) y no vistas (derecha)")
    ax.set_xticks(x, groups, rotation=30, ha="right", fontsize=8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-by-force.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "freeze", "run"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--model", type=Path, default=Path("results/touch-alarm-confirmation-v1"))
    parser.add_argument("--frozen", type=Path, default=Path("results/touch-generalization-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/touch-generalization-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    network, threshold = args.model / "touch_alarm-noisy.pt", read_json(args.model / "offline-noisy.json")["candidates"][THRESHOLD]["threshold"]
    theta = np.array(read_json(args.maneuver)["parameters"])
    hashes = {"network": hashlib.sha256(network.read_bytes()).hexdigest(), "maneuver": hashlib.sha256(args.maneuver.read_bytes()).hexdigest()}
    shard = partial(run_shard, args.source, args.pilot, network, theta, threshold)

    if args.phase == "screen":
        rows = simulate(args, partial(shard, tuple(UNSEEN)), SCREEN_SEEDS, ("continue",))
        rates = {force: float(np.mean([row["fell"] for row in rows if row["force"] == force])) for force in UNSEEN}
        args.frozen.mkdir(parents=True, exist_ok=True)
        write_json(args.frozen / "force-screen.json", {
            "seeds": SCREEN_SEEDS, "rule": f"Keep unseen forces with at least {MIN_FALL_RATE:.0%} falls without any maneuver. No alarm was run",
            "fall_rate": rates, "kept": [force for force, rate in rates.items() if rate >= MIN_FALL_RATE]})
        print(json.dumps(rates, indent=1))
        return
    kept = read_json(args.frozen / "force-screen.json")["kept"]
    if args.phase == "freeze":
        if (args.frozen / "protocol.json").exists():
            parser.error("The protocol is already frozen")
        write_json(args.frozen / "protocol.json", {
            "seeds": SEEDS, "frictions": FRICTIONS, "force_onset_frames": [ONSETS[0], ONSETS[1] - 1], "arms": ARMS,
            "known_forces": KNOWN, "unseen_forces": {force: UNSEEN[force] for force in kept}, "threshold": threshold, "threshold_choice": "half_dv of offline-noisy.json. Chosen on used seeds, because the previous threshold raised more control alarms than dv (95 and 72)", "sha256": hashes,
            "sensor_noise": {"additive_n": NOISE_N, "gain": NOISE_GAIN}, "network_and_maneuver_retrained": False,
            "corrected_criterion": {
                "useful_alarm": f"After the force starts and at least {MIN_LEAD} frames before the first support loss within {WINDOW} frames of its start. No maximum lead",
                "late_loss": "Support loss with no dv alarm before it", "minimum_coverage_of_late_losses": MIN_COVERAGE, "minimum_seeds": MIN_SEEDS,
                "minimum_retention_of_useful_dv_alarms": MIN_RETENTION,
                "budgets": f"No more control alarms than dv, and no more alarms without a support loss in the next {WINDOW} frames than dv",
                "net_gain": "95% interval of useful alarms gained over dv above zero", "forces": "Both known ramps and controls",
                "changed_from_original": f"The maximum lead of 5 frames, also in the second budget, becomes the {WINDOW}-frame loss window",
                "why": "The original criterion failed because touch warned 7-20 frames before 23 of 24 losses that dv warned 2-5 frames before",
                "reporting": "The original criterion is reported next to the corrected one"},
            "fall_rules": {name: f"{family} forces: upper bound of touch minus {ref} below {limit:+} points" for name, (family, ref, limit) in FALL_RULES.items()},
            "falls": "Within the trial or one second later", "interval_level": LEVEL, "stopping": "One run, no interim look"})
        print("frozen:", ", ".join(kept))
        return
    frozen = read_json(args.frozen / "protocol.json")
    assert frozen["sha256"] == hashes and frozen["threshold"] == threshold and list(frozen["unseen_forces"]) == kept
    seeds, forces = list(args.seeds or frozen["seeds"]), (*KNOWN, *kept)
    args.output.mkdir(parents=True, exist_ok=False)
    shard = partial(shard, forces)
    rows = simulate(args, shard, seeds, ("continue", "dv", "touch"))
    rows += simulate(args, shard, seeds, ("yoked",), yoke(rows, seeds, forces))
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(forces) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds, kept)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary, kept)
    print(json.dumps({key: summary[key] for key in ("confirmed", "corrected_criterion", "fall_tests")}, indent=1))


if __name__ == "__main__":
    main()
