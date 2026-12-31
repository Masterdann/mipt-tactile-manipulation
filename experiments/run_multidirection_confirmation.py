"""Confirm the alarm trained on many push directions, with forces its training never contained and harmless pushes.

screen: count falls without any maneuver on used seeds, for the reserved and harmless pushes.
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

from run_alarm_intervention import (
    ACTUATORS, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, matched_reset, read_json, run_episode, sensor_groups,
    write_json, write_rows,
)
from run_catch_resume_confirmation import CatchController, falls_later
from run_closed_loop import compute_outcomes
from run_touch_alarm_confirmation import NewTouchController
from run_touch_generalization import KNOWN, MIN_FALL_RATE, RAMP, UNSEEN, Bootstrap, coverage, noise_for
from run_touch_loop_pilot import PilotController, TouchEnsemble
from search_recovery_ceiling import EXTRA
from train_multidirection_alarm import RESERVED, RESERVED_CONE_DEG, VALIDATION_SEEDS
from train_touch_alarm import NOISE_GAIN, NOISE_N, ONSETS, TOUCH_CHANNELS, OnlineTouchAlarm, wide_start


SEEDS = tuple(range(23400, 23784))
SCREEN_SEEDS = VALIDATION_SEEDS[:48]
ABRUPT, WAVE, STRONG = UNSEEN["up_abrupt"][1], UNSEEN["up_wave"][1], tuple(1.5 * value for value in RAMP)
SHAPES = {"+x+y": "abrupt", "-x+y": "wave", "+x+y+up": "wave", "-x+y+up": "abrupt", "+x-y+up": "abrupt", "-x-y+up": "wave"}
NEW = {f"{name}_{shape}": (RESERVED[name], {"abrupt": ABRUPT, "wave": WAVE}[shape]) for name, shape in SHAPES.items()}
HARMLESS = {"x-_strong": UNSEEN["x-_strong"], "y-_strong": UNSEEN["y-_strong"], "down_strong": ((0., 0., -1.), STRONG)}
ARMS = ("continue", "dv", "old_touch", "touch")
MARGIN_PP, LEVEL = 1., 1 - .05 / 6
# name: (group of forces, reference arm, limit in points for the upper bound of touch minus reference, in falls)
FALL_RULES = {
    "earlier_unseen_as_good_as_dv": ("earlier_unseen", "dv", MARGIN_PP), "reserved_as_good_as_dv": ("reserved", "dv", MARGIN_PP),
    "known_as_good_as_dv": ("known", "dv", MARGIN_PP), "lateral_better_than_old_touch": ("lateral_y+", "old_touch", 0.),
    "reserved_better_than_nothing": ("reserved", "continue", 0.), "harmless_stays_harmless": ("harmless", "continue", MARGIN_PP)}


def earlier_forces():
    return read_json(Path("results/touch-generalization-v1/force-screen.json"))["kept"]


def all_forces():
    return {**KNOWN, **{name: UNSEEN[name] for name in earlier_forces()}, **NEW, **HARMLESS}


def reading_noise(seed, friction, force):
    if force in KNOWN or force in UNSEEN:
        return noise_for(seed, friction, force)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), round(100 * friction), 200 + [*NEW, *HARMLESS].index(force), 31]))
    return rng.standard_normal((2, STEPS + EXTRA, TOUCH_CHANNELS), dtype=np.float32)


def run_shard(source, pilot, alarms_spec, theta, forces, arms, job):
    """alarms_spec maps each touch arm to its network file and threshold."""
    friction, seeds = job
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
        nets = {arm: (OnlineTouchAlarm(path, [groups[digit] for digit in ACTUATORS]), threshold) for arm, (path, threshold) in alarms_spec.items()}
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, friction)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        for seed in seeds:
            start = wide_start(seed)
            for force, (direction, profile) in forces.items():
                reference = None
                for arm in arms:
                    common = dict(ensemble=ensemble, detectors=detectors, scheduled=None, **settings)
                    if arm == "continue":
                        controller = partial(PilotController, arm="continue", **common)
                    elif arm == "dv":
                        controller = partial(CatchController, arm="dv", theta=theta, **common)
                    else:
                        alarm_net, threshold = nets[arm]
                        controller = partial(NewTouchController, arm="yoked", theta=theta, alarm=alarm_net, new_threshold=threshold, delay=0,
                                             noise=reading_noise(seed, friction, force), **common)
                    run, agent, yaw = run_episode(env, seed, hold, "feedback", drive, groups, actuators, start,
                                                  Pulse(direction, 0., len(profile)), controller=controller,
                                                  reset_scene=reset, pulse_profile_n=profile)
                    alarms = np.flatnonzero(agent.alarms)
                    alarm = int(alarms[0]) if len(alarms) and arm != "continue" else None
                    reference = run if reference is None else reference
                    cut = STEPS if alarm is None else alarm
                    np.testing.assert_array_equal(run.states[:cut + 1], reference.states[:cut + 1])
                    outcome, signals = compute_outcomes(run, start, yaw=yaw)
                    rows.append({
                        "seed": seed, "friction": friction, "force": force, "arm": arm, "force_start": start, "alarm_frame": alarm,
                        "fell": outcome["dropped"] or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m),
                        "goal_reached": outcome["goal_reached"], "final_yaw_error_deg": outcome["final_yaw_error_deg"],
                        "loss_frames": " ".join(map(str, np.flatnonzero(signals["support_loss_onset"]))) if arm == "continue" else "",
                    })
    finally:
        env.close()
    return rows


def simulate(args, shard, seeds):
    jobs = [(mu, seeds[i:i + 2]) for i in range(0, len(seeds), 2) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return [row for block in pool.map(shard, jobs) for row in block]


def summarize(rows, seeds, earlier, reserved):
    bootstrap = Bootstrap(seeds)
    table = {(row["seed"], row["friction"], row["force"], row["arm"]): row for row in rows}
    keys = sorted({key[:3] for key in table})
    members = {"known": ("ramp", "ramp20"), "earlier_unseen": earlier, "lateral_y+": ("y+_same", "y+_strong"), "reserved": reserved,
               "harmless": tuple(HARMLESS)}
    groups = {name: [key for key in keys if key[2] in forces] for name, forces in members.items()}

    def count(group, arm):
        chosen = [table[(*key, arm)] for key in group]
        delays = [row["alarm_frame"] - row["force_start"] for row in chosen if row["alarm_frame"] is not None]
        silent = sum(table[(*key, "continue")]["fell"] and table[(*key, arm)]["alarm_frame"] is None for key in group)
        return {"trials": len(chosen), "falls": sum(row["fell"] for row in chosen), "goals": sum(row["goal_reached"] for row in chosen),
                "alarms": len(delays), "alarms_before_force": sum(delay <= 0 for delay in delays),
                "median_delay": float(np.median(delays)) if delays else None, "silent_in_nominal_falls": silent}

    def compare(group, metric, ref, level=.95):
        return bootstrap([key[0] for key in group],
                         [float(table[(*key, "touch")][metric]) - float(table[(*key, ref)][metric]) for key in group], level)

    tests = {name: {**compare(groups[family], "fell", ref, LEVEL), "limit_pp": limit} for name, (family, ref, limit) in FALL_RULES.items()}
    nominal = [key for key in keys if key[2] in KNOWN]
    corrected = coverage(table, nominal, bootstrap, max_lead=None)
    groups.update({force: [key for key in keys if key[2] == force] for force in ("control", "ramp", "ramp20", *earlier, *reserved, *HARMLESS)})
    return {"confirmed": {**{name: item["interval_pp"][1] < item["limit_pp"] for name, item in tests.items()}, "corrected_criterion": corrected["passed"]},
            "fall_tests": tests, "corrected_criterion": corrected, "original_criterion": coverage(table, nominal, bootstrap, max_lead=5),
            "arms": {name: {arm: count(group, arm) for arm in ARMS} for name, group in groups.items()},
            "touch_minus": {name: {ref: {metric: compare(group, metric, ref) for metric in ("fell", "goal_reached")} for ref in ARMS[:-1]}
                            for name, group in groups.items()}}


def plot(output, summary, earlier, reserved):
    forces = ("ramp", "ramp20", *earlier, *reserved, *HARMLESS)
    fig = Figure(figsize=(17, 4.6), layout="constrained")
    ax, x = fig.subplots(), np.arange(len(forces))
    styles = (("continue", "Sin maniobra", "#cbd5e1"), ("dv", "Δv", "#64748b"), ("old_touch", "Tacto anterior", "#99d5cc"), ("touch", "Tacto nuevo", "#0f766e"))
    for i, (arm, label, color) in enumerate(styles):
        rates = [100 * summary["arms"][force][arm]["falls"] / summary["arms"][force][arm]["trials"] for force in forces]
        ax.bar(x + (i - 1.5) * .21, rates, .21, label=label, color=color)
    edges = np.cumsum([2, len(earlier), len(reserved)])
    for edge in edges:
        ax.axvline(edge - .5, color="#94a3b8", linestyle=":")
    for left, name in zip((0, *edges), ("Conocidas", "Prueba anterior", "Reservadas", "Inofensivas")):
        ax.text(left - .45, 1.01, name, transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_ylabel("Caídas (%)")
    ax.set_xticks(x, forces, rotation=35, ha="right", fontsize=8)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-by-force.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "freeze", "run"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--previous", type=Path, default=Path("results/touch-alarm-confirmation-v1"))
    parser.add_argument("--frozen", type=Path, default=Path("results/multidirection-alarm-v1"), help="Holds the network, screen and protocol")
    parser.add_argument("--output", type=Path, default=Path("runs/multidirection-confirmation-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    theta = np.array(read_json(args.maneuver)["parameters"])
    spec = {"old_touch": (args.previous / "touch_alarm-noisy.pt", read_json(args.previous / "offline-noisy.json")["candidates"]["half_dv"]["threshold"]),
            "touch": (args.frozen / "touch_alarm-multidirection.pt", read_json(args.frozen / "offline.json")["threshold"])}
    shard = partial(run_shard, args.source, args.pilot)

    if args.phase == "screen":
        rows = simulate(args, partial(shard, {}, theta, {**NEW, **HARMLESS}, ("continue",)), SCREEN_SEEDS)
        rates = {force: float(np.mean([row["fell"] for row in rows if row["force"] == force])) for force in (*NEW, *HARMLESS)}
        write_json(args.frozen / "force-screen.json", {
            "seeds": SCREEN_SEEDS, "rule": f"Keep reserved forces with at least {MIN_FALL_RATE:.0%} falls without any maneuver. No alarm was run",
            "fall_rate": rates, "kept": [force for force in NEW if rates[force] >= MIN_FALL_RATE]})
        print(json.dumps(rates, indent=1))
        return
    reserved, earlier = read_json(args.frozen / "force-screen.json")["kept"], earlier_forces()
    forces = {name: force for name, force in all_forces().items() if name not in NEW or name in reserved}
    fixed = json.loads(json.dumps({
        "forces": forces, "thresholds": {arm: item[1] for arm, item in spec.items()},
        "sha256": {"maneuver": hashlib.sha256(args.maneuver.read_bytes()).hexdigest(),
                   **{arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, (path, _) in spec.items()}}}))
    if args.phase == "freeze":
        if (args.frozen / "protocol.json").exists():
            parser.error("The protocol is already frozen")
        write_json(args.frozen / "protocol.json", {
            "seeds": SEEDS, "frictions": FRICTIONS, "force_onset_frames": [ONSETS[0], ONSETS[1] - 1], "arms": ARMS, **fixed,
            "earlier_unseen": earlier, "reserved": reserved, "harmless": tuple(HARMLESS),
            "reserved_from_training": f"Directions within {RESERVED_CONE_DEG} degrees of the reserved ones, and the abrupt and wave shapes",
            "sensor_noise": {"additive_n": NOISE_N, "gain": NOISE_GAIN}, "falls": "Within the trial or one second later",
            "rules": {name: f"{family}: upper bound of touch minus {ref} below {limit:+} points" for name, (family, ref, limit) in FALL_RULES.items()},
            "corrected_criterion": "As defined in results/touch-generalization-v1/protocol.json", "interval_level": LEVEL,
            "stopping": "One run, no interim look"})
        print("frozen:", len(forces), "forces; reserved:", ", ".join(reserved))
        return
    frozen = read_json(args.frozen / "protocol.json")
    assert all(frozen[key] == value for key, value in fixed.items())
    seeds = list(args.seeds or frozen["seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = simulate(args, partial(shard, spec, theta, forces, ARMS), seeds)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(forces) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds, earlier, reserved)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary, earlier, reserved)
    print(json.dumps({key: summary[key] for key in ("confirmed", "fall_tests")}, indent=1))


if __name__ == "__main__":
    main()
