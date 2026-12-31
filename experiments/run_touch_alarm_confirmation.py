"""Test the retrained touch alarm, reading a noisy sensor, with the frozen catch-and-resume maneuver.

select:  compare thresholds in closed loop on half of the validation seeds of train_touch_alarm.py.
delay:   compare how long to wait between the alarm and the maneuver on the other half.
confirm: run the frozen alarm on new seeds against the old touch alarm, dv, another seed's timing and a fixed clock.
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

from record_rollout import MIN_SUPPORTING_FINGERS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FRICTIONS, STEPS, Drive, Pulse, controller_from, matched_reset, read_json, run_episode,
    sensor_groups, write_json, write_rows,
)
from run_catch_resume_confirmation import CatchController, falls_later
from run_closed_loop import compute_outcomes
from run_touch_loop_pilot import BOOT_SEED, FIRST_FRAME, PROFILES, RAMPS, PilotController, TouchEnsemble, yoked_schedule
from train_touch_alarm import NOISE_GAIN, NOISE_N, ONSETS, VALIDATION_SEEDS, OnlineTouchAlarm, add_noise, sensor_noise, wide_start


SEEDS = tuple(range(21100, 21484))
CLOCK_FRAME = 21
DELAYS, FALL_PRICE = (0, 2, 4, 6, 8), 5
# arm: source of the alarm. All arms except continue use the same maneuver.
CONFIRM = {"continue": "continue", "dv": "dv", "old_touch": "touch", "new_touch": "new", "clock": CLOCK_FRAME, "yoked": "yoked"}
BOOTS, LEVEL, MARGIN_PP = 20000, 1 - .05 / 3, 1.
PRIMARY = {"beats_old_touch": ("old_touch", 0.), "timing_information": ("yoked", 0.), "as_good_as_dv": ("dv", MARGIN_PP)}
METRICS = ("fell", "goal_reached")


class NewTouchController(CatchController):
    """Catch and resume a fixed delay after the first alarm of the retrained network. The alarm sees only noisy touch."""

    def __init__(self, *args, alarm, new_threshold, delay, noise, **kwargs):
        super().__init__(*args, **kwargs)
        self.new_alarm, self.new_threshold, self.touch_noise = alarm.restart(), new_threshold, noise
        self.new_streak, self.new_ready, self.delay, self.detected_at = 0, False, delay, None

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        score, _ = super().alarm_decision(gate, speed, tactile, peaks, yaw, position)
        frame = len(self.modes)
        reading = add_noise(np.asarray(tactile, dtype=np.float32), self.touch_noise[:, frame])
        fingers = [reading[group].max() for group in self.new_alarm.channels]
        touching = np.count_nonzero(np.array(fingers) >= SUPPORT_THRESHOLD_N) >= MIN_SUPPORTING_FINGERS
        self.new_streak = self.new_streak + 1 if touching else 0
        self.new_ready |= self.new_streak >= STABLE_SAMPLES
        # The network always reads the frame, so that its memory has no gaps.
        value = self.new_alarm(reading)
        if self.detected_at is None and self.new_ready and frame >= FIRST_FRAME and value >= self.new_threshold:
            self.detected_at = frame
        return score, self.detected_at is not None and frame == self.detected_at + self.delay


def run_shard(source, pilot, network, theta, job):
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
            for case, profile in PROFILES.items():
                reference = None
                for arm, trigger in arms.items():
                    fixed = trigger if isinstance(trigger, int) else (schedule or {}).get((seed, case))
                    common = dict(ensemble=ensemble, detectors=detectors, scheduled=fixed, **settings)
                    if trigger == "continue":
                        controller = partial(PilotController, arm="continue", **common)
                    elif isinstance(trigger, tuple) or trigger == "new":
                        threshold, delay = trigger if isinstance(trigger, tuple) else schedule["touch"]
                        controller = partial(NewTouchController, arm="yoked", theta=theta, alarm=alarm_net, new_threshold=threshold, delay=delay,
                                             noise=sensor_noise(seed, friction, case), **{**common, "scheduled": None})
                    else:
                        controller = partial(CatchController, arm=trigger if trigger in ("dv", "touch") else "yoked", theta=theta, **common)
                    run, agent, yaw = run_episode(env, seed, hold, "feedback", drive, groups, actuators, start,
                                                  Pulse(DIRECTION, 0., len(profile)), controller=controller,
                                                  reset_scene=reset, pulse_profile_n=profile)
                    alarms = np.flatnonzero(agent.alarms)
                    alarm = int(alarms[0]) if len(alarms) and arm != "continue" else None
                    reference = run if reference is None else reference
                    if "continue" in arms:
                        cut = STEPS if alarm is None else alarm
                        np.testing.assert_array_equal(run.states[:cut + 1], reference.states[:cut + 1])
                    outcome, _ = compute_outcomes(run, start, yaw=yaw)
                    rows.append({
                        "seed": seed, "friction": friction, "profile": case, "arm": arm, "force_start": start, "alarm_frame": alarm,
                        "fell_in_trial": outcome["dropped"],
                        "fell": outcome["dropped"] or falls_later(env, agent, hold[0], run.motion.cube_above_palm_m),
                        "goal_reached": outcome["goal_reached"], "final_yaw_error_deg": outcome["final_yaw_error_deg"],
                    })
    finally:
        env.close()
    return rows


def simulate(args, shard, seeds, arms, schedule):
    jobs = [(mu, seeds[i:i + 8], arms, schedule(mu)) for i in range(0, len(seeds), 8) for mu in FRICTIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return [row for block in pool.map(shard, jobs) for row in block]


def count(rows, arm):
    ramps = [row for row in rows if row["arm"] == arm and row["profile"] in RAMPS]
    controls = [row for row in rows if row["arm"] == arm and row["profile"] == "control"]
    delays = [row["alarm_frame"] - row["force_start"] for row in ramps if row["alarm_frame"] is not None]
    return {"trials": len(ramps), "falls": sum(row["fell"] for row in ramps), "falls_in_trial": sum(row["fell_in_trial"] for row in ramps),
            "goals": sum(row["goal_reached"] for row in ramps), "falls_without_alarm": sum(row["fell"] and row["alarm_frame"] is None for row in ramps),
            "alarms": len(delays), "alarms_before_force": sum(delay <= 0 for delay in delays),
            "median_delay": float(np.median(delays)) if delays else None, "controls": len(controls),
            "control_alarms": sum(row["alarm_frame"] is not None for row in controls), "control_falls": sum(row["fell"] for row in controls),
            "control_goals": sum(row["goal_reached"] for row in controls)}


def summarize(rows, seeds):
    sample = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(BOOTS, len(seeds)))
    index = {seed: i for i, seed in enumerate(seeds)}
    table = {(row["seed"], row["friction"], row["profile"], row["arm"]): row for row in rows if row["profile"] in RAMPS}
    keys = sorted({key[:3] for key in table})
    cluster = np.array([index[key[0]] for key in keys])

    def compare(metric, ref, level=.95):
        delta = np.array([float(table[(*key, "new_touch")][metric]) - float(table[(*key, ref)][metric]) for key in keys])
        means = np.bincount(cluster, weights=delta, minlength=len(seeds))[sample].sum(axis=1) / len(keys)
        return {"delta_pp": 100 * float(delta.mean()), "level": level, "gained": int((delta > 0).sum()), "lost": int((delta < 0).sum()),
                "interval_pp": (100 * np.quantile(means, [(1 - level) / 2, (1 + level) / 2])).tolist()}

    primary = {name: compare("fell", ref, LEVEL) for name, (ref, _) in PRIMARY.items()}
    return {"arms": {arm: count(rows, arm) for arm in CONFIRM}, "primary": primary,
            "confirmed": {name: primary[name]["interval_pp"][1] < limit for name, (_, limit) in PRIMARY.items()},
            "new_touch_minus": {ref: {metric: compare(metric, ref) for metric in METRICS} for ref in CONFIRM if ref != "new_touch"},
            "by_profile": {case: {arm: count([r for r in rows if r["profile"] == case], arm) for arm in CONFIRM} for case in RAMPS},
            "by_friction": {f"{mu:.2f}": {arm: count([r for r in rows if r["friction"] == mu], arm) for arm in CONFIRM} for mu in FRICTIONS}}


def plot(output, summary):
    names = ("Sin\nmaniobra", "Δv", "Tacto\nanterior", "Tacto\nnuevo", "Reloj\n(paso 21)", "Momento\najeno")
    arms = summary["arms"]
    fig = Figure(figsize=(12, 4), layout="constrained")
    colors = ["#0f766e" if arm == "new_touch" else "#94a3b8" for arm in CONFIRM]
    for ax, (metric, title) in zip(fig.subplots(1, 2), (("falls", "Caídas"), ("goals", "Giros exitosos"))):
        ax.bar_label(ax.bar(names, [arms[arm][metric] for arm in CONFIRM], color=colors))
        ax.set_title(f"{title} de {arms['continue']['trials']}")
        ax.margins(y=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-and-goals.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "delay", "confirm"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--model", type=Path, default=Path("runs/touch-alarm-v2"), help="Folder with the network and offline-noisy.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    network = args.model / "touch_alarm-noisy.pt"
    theta = np.array(read_json(args.maneuver)["parameters"])
    shard = partial(run_shard, args.source, args.pilot, network, theta)
    candidates = read_json(args.model / "offline-noisy.json")["candidates"]

    if args.phase == "select":
        seeds = list(args.seeds or VALIDATION_SEEDS[::2])
        arms = {"continue": "continue", "dv": "dv", **{f"touch_{name}": (item["threshold"], 0) for name, item in candidates.items()}}
        assert len(arms) == 2 + len(candidates)
        rows = simulate(args, shard, seeds, arms, lambda mu: None)
        result = {arm: count(rows, arm) for arm in arms}
        pick = min(candidates, key=lambda name: (result[f"touch_{name}"]["falls"], -result[f"touch_{name}"]["goals"]))
        report = {"seeds": seeds, "rule": "Fewest falls, then most goals", "picked": pick,
                  "threshold": candidates[pick]["threshold"], "arms": result}
        if not args.seeds:
            write_json(args.model / "selected.json", report)
        print(json.dumps(report["arms"], indent=1), "\npicked", pick)
        return

    if args.phase == "delay":
        selected = read_json(args.model / "selected.json")
        seeds = list(args.seeds or VALIDATION_SEEDS[1::2])
        arms = {"continue": "continue", "dv": "dv", **{f"wait_{wait}": (selected["threshold"], wait) for wait in DELAYS}}
        rows = simulate(args, shard, seeds, arms, lambda mu: None)
        result = {arm: count(rows, arm) for arm in arms}
        # A plain score of falls and goals, because single falls are too few to rank delays.
        pick = max(DELAYS, key=lambda wait: result[f"wait_{wait}"]["goals"] - FALL_PRICE * result[f"wait_{wait}"]["falls"])
        if not args.seeds:
            write_json(args.model / "delay.json", {"seeds": seeds, "rule": f"Most goals minus {FALL_PRICE} times falls", "picked": pick, "arms": result})
        print(json.dumps(result), "\npicked", pick)
        return

    seeds, output = list(args.seeds or SEEDS), args.output or Path("runs/touch-alarm-confirmation-v1")
    touch = (read_json(args.model / "selected.json")["threshold"], read_json(args.model / "delay.json")["picked"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "seeds": seeds, "frictions": FRICTIONS, "profiles_n": PROFILES, "arms": CONFIRM, "force_onset_frames": [ONSETS[0], ONSETS[1] - 1],
        "threshold": touch[0], "delay_frames": touch[1], "sensor_noise": {"additive_n": NOISE_N, "gain": NOISE_GAIN,
                                                               "applies_to": "Input of new_touch only. old_touch reads touch without noise"},
        "network_sha256": hashlib.sha256(network.read_bytes()).hexdigest(), "maneuver_sha256": hashlib.sha256(args.maneuver.read_bytes()).hexdigest(),
        "primary": PRIMARY, "metric": "Falls within the trial or one second later, both ramps, three frictions", "interval_level": LEVEL,
        "rules": {"beats_old_touch": "Interval of new_touch minus old_touch below zero",
                  "timing_information": "Interval of new_touch minus yoked below zero",
                  "as_good_as_dv": f"Upper bound of new_touch minus dv below +{MARGIN_PP} point"},
        "stopping": "One run, no interim look",
    })
    first_arms = {arm: trigger for arm, trigger in CONFIRM.items() if arm != "yoked"}
    rows = simulate(args, shard, seeds, first_arms, lambda mu: {"touch": touch})
    donors = yoked_schedule([{**row, "arm": "touch"} for row in rows if row["arm"] == "new_touch"], seeds)
    rows += simulate(args, shard, seeds, {"yoked": "yoked"}, donors.get)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(PROFILES) * len(CONFIRM)
    write_rows(output / "episodes.csv", rows)
    summary = summarize(rows, seeds)
    write_json(output / "summary.json", summary)
    plot(output, summary)
    print(json.dumps({key: summary[key] for key in ("confirmed", "arms", "primary")}, indent=1))


if __name__ == "__main__":
    main()
