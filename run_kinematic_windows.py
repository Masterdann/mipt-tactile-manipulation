"""Measure responses to fixed pulses triggered inside predeclared kinematic windows."""

import argparse
import csv
import gzip
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import (
    ACTUATORS, ARMS, BOOTSTRAP_REPS, BOOTSTRAP_SEED, DIRECTION, ENV_ID, FIXED_THRESHOLD,
    FRAME_FIELDS, FRICTIONS, METRICS, PROFILES, STEP_S, STEPS, Drive, Pulse, controller_from,
    evaluation_start, features_at_alarm, log_trial, matched_reset, read_json, run_episode,
    sensor_groups, verify_archive, verify_pair, write_json, write_rows,
)
from run_selective_alarm_validation import verify_selected
from record_rollout import PULSE_START_STEP

SEEDS = tuple(range(6200, 6584))
SMOKE_SEEDS = (6195, 6196, 6197, 6198, 6199, 6584)
FRAMES = tuple(range(22, 45))
WINDOWS = {"w1": (1., 2.), "w2": (2., 3.)}
BANDS = ("low", "mid", "high")
CELLS = tuple((window, band) for window in WINDOWS for band in BANDS)
PROFILE = PROFILES["abrupt"]
OFFSETS = (-5, -4, -3, -2, -1, 0)
MOTION_FIELDS = (
    "cube_in_palm_m", "cube_above_palm_m", "palm_quat", "cube_quat", "finger_tangential_speed_m_s",
)


def earliest_entries(trial, seed, friction):
    _, agent, yaw = trial
    peaks = np.asarray(agent.peaks_trace)
    rate = np.r_[np.nan, np.diff(yaw) / STEP_S]
    alerted = np.maximum.accumulate(agent.alarms)
    selected, rows = {}, []
    for frame in FRAMES:
        current_yaw, speed = float(yaw[frame]), float(rate[frame])
        load = float(peaks[frame].sum())
        window = next((name for name, (lower, upper) in WINDOWS.items() if lower <= current_yaw < upper), None)
        band = "low" if load < .5 else "mid" if load < 1. else "high"
        gate = bool(agent.gates[frame])
        eligible = gate and not alerted[frame] and window is not None and 4. <= speed < 8.
        entry = eligible and (window, band) not in selected
        record = {
            "seed": seed, "friction": friction, "frame": frame, "time_s": frame * STEP_S,
            "yaw_deg": current_yaw, "yaw_rate_deg_s": speed, "digit_peak_sum_n": load,
            "window": window, "load_band": band, "gate": gate, "alarm_seen": bool(alerted[frame]),
            "eligible": bool(eligible), "selected_first": bool(entry),
        }
        rows.append(record)
        if entry:
            selected[(window, band)] = record
    return selected, rows


def verify_pulse_prefix(nominal, pulsed, p):
    first, a, yaw = nominal
    second, b, other_yaw = pulsed
    for name in ("time", "states", "poses", "contact_forces"):
        np.testing.assert_array_equal(getattr(first, name)[:p + 1], getattr(second, name)[:p + 1], err_msg=name)
    for name in MOTION_FIELDS:
        np.testing.assert_array_equal(getattr(first.motion, name)[:p + 1], getattr(second.motion, name)[:p + 1], err_msg=name)
    for name in ("scores", "gates", "alarms", "counts", "peaks_trace", "velocity_changes"):
        np.testing.assert_array_equal(getattr(a, name)[:p + 1], getattr(b, name)[:p + 1], err_msg=name)
    np.testing.assert_array_equal(first.actions[:p], second.actions[:p])
    np.testing.assert_array_equal(yaw[:p + 1], other_yaw[:p + 1])


def run_friction(output, source, prior, seeds, mu):
    gym.register_envs(gymnasium_robotics)
    folder = output / f"mu-{mu:.2f}"
    (folder / "traces").mkdir(parents=True)
    env = gym.make(ENV_ID)
    drive, controller = Drive(**prior["drive"]), controller_from(prior)
    pairs, aligned, scan, initial = [], [], [], {}
    audit = dict(pairs_verified=0, prefix_arms_verified=0, no_alarm_exact=0, archived_replay=None)
    shard = output / f"frames-mu-{mu:.2f}.csv.gz"
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, mu)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)

        def execute(seed, arm, pulse, profile=None, *, start=None):
            if start is None:
                start = evaluation_start(seed)
            return run_episode(env, seed, hold, ARMS[arm], drive, groups, actuators, start, pulse,
                               controller=controller, reset_scene=reset, pulse_profile_n=profile)

        if mu == FRICTIONS[0]:
            audit["archived_replay"] = verify_archive(execute, source, prior)
        nominal_pulse = Pulse(DIRECTION, 0., 1)
        pulse = Pulse(DIRECTION, 0., len(PROFILE))
        with gzip.open(shard, "wt", encoding="utf-8", newline="", compresslevel=3) as file:
            writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
            if mu == FRICTIONS[0]:
                writer.writeheader()
            for index, seed in enumerate(seeds, 1):
                nominal = execute(seed, "continue", nominal_pulse, PROFILES["control"], start=FRAMES[0])
                initial[seed] = nominal[0].states[0]
                entries, scans = earliest_entries(nominal, seed, mu)
                scan.extend(scans)
                for (window, band), trigger in entries.items():
                    p = trigger["frame"]
                    case = f"{window}-{band}"
                    trials = {arm: execute(seed, arm, pulse, PROFILE, start=p) for arm in ARMS}
                    first, second = trials.values()
                    force = np.zeros(STEPS)
                    force[p:p + len(PROFILE)] = PROFILE
                    alarm = verify_pair(first, second, force)
                    for trial in trials.values():
                        verify_pulse_prefix(nominal, trial, p)
                        audit["prefix_arms_verified"] += 1
                    if alarm is None:
                        verify_selected(first, second)
                    audit["pairs_verified"] += 1
                    audit["no_alarm_exact"] += int(alarm is None)
                    features = features_at_alarm(first, alarm)
                    logged = {arm: log_trial(folder, writer, seed, mu, case, arm, pulse, trial, alarm,
                                            start=p, profile=PROFILE) for arm, trial in trials.items()}
                    a, b = logged["continue"], logged["intervene"]
                    assert a["pulse_start_action"] == b["pulse_start_action"] == p
                    base = {
                        "seed": seed, "friction": mu, "window": window, "load_band": band, "condition": case,
                        "pulse_action": p, "pulse_observation_time_s": float(first[0].time[p]),
                        "yaw_p_deg": trigger["yaw_deg"], "yaw_rate_p_deg_s": trigger["yaw_rate_deg_s"],
                        "digit_peak_sum_n_p": trigger["digit_peak_sum_n"], "first_alarm_frame": alarm,
                        "alarm_latency": alarm - p if alarm is not None else None,
                    }
                    pair = {**base, **features}
                    for arm, row in logged.items():
                        for key in (*METRICS, "first_drop_frame", "pause_frame", "resume_frame", "trace"):
                            pair[f"{key}_{arm}"] = row[key]
                    cont, treat = a["dropped"], b["dropped"]
                    pair.update(rescue=cont and not treat, new_drop=treat and not cont,
                                both_drop=cont and treat, both_survive=not cont and not treat)
                    peaks = np.asarray(first[1].peaks_trace)
                    for offset in OFFSETS:
                        frame = alarm + offset if alarm is not None else None
                        load = float(peaks[frame].sum()) if frame is not None else None
                        pair[f"digit_peak_sum_n_{offset:+d}"] = load
                        if frame is not None:
                            aligned.append({**base, "frame": frame, "offset": offset,
                                            "available": "alarm_before_action" if offset == 0 else "strict_pre_alarm",
                                            "digit_peak_sum_n": load, "delta_v_m_s": first[1].velocity_changes[frame],
                                            "estimated_supports": int(first[1].counts[frame]),
                                            **{f"touch_peak_{digit}_n": float(peaks[frame, d])
                                               for d, digit in enumerate(ACTUATORS)}})
                    pairs.append(pair)
                if index % 48 == 0 or index == len(seeds):
                    print(f"μ={mu:.2f} · {index}/{len(seeds)} seeds, {len(pairs)} pairs", flush=True)
    finally:
        env.close()
    return pairs, aligned, scan, audit, initial, shard


def describe(rows, available):
    result = {"entered": len(rows), "not_entered": available - len(rows),
              "alarms": sum(r["first_alarm_frame"] is not None for r in rows),
              "strictly_postpulse_alarms": sum(r["alarm_latency"] is not None and r["alarm_latency"] > 0 for r in rows),
              "zero_unloading_alarms": sum(r["unloading_ratio"] == 0. for r in rows)}
    for outcome in ("rescue", "new_drop", "both_drop", "both_survive"):
        result[outcome] = sum(r[outcome] for r in rows)
    result["rescue_risk"] = result["rescue"] / len(rows) if rows else None
    result["metrics"] = {}
    for key in METRICS:
        result["metrics"][key] = {}
        for arm in ARMS:
            values = [r[f"{key}_{arm}"] for r in rows if r[f"{key}_{arm}"] is not None]
            result["metrics"][key][arm] = {"n": len(values), "mean": float(np.mean(values)) if values else None}
    return result


def compare(rows, window, seeds, sample):
    index = {seed: i for i, seed in enumerate(seeds)}

    def risk(cell):
        indices = np.array([index[r["seed"]] for r in cell], dtype=int)
        outcomes = np.array([r["rescue"] for r in cell], dtype=float)
        counts = np.bincount(indices, minlength=len(seeds))[sample].sum(axis=1)
        rescued = np.bincount(indices, weights=outcomes, minlength=len(seeds))[sample].sum(axis=1)
        ratios = np.divide(rescued, counts, out=np.full(counts.shape, np.nan, dtype=float), where=counts > 0)
        return float(outcomes.mean()) if cell else None, ratios

    def bands(cell):
        return [risk([r for r in cell if r["load_band"] == band]) for band in ("low", "high")]

    def estimation(low, high):
        (lo, lo_sample), (hi, hi_sample) = low, high
        if lo is None or hi is None:
            return dict(risk_low=lo, risk_high=hi, difference=None, ci_95=None, valid_replicates=0)
        difference = lo_sample - hi_sample
        usable = np.isfinite(difference)
        return dict(risk_low=lo, risk_high=hi, difference=lo - hi,
                    ci_95=np.quantile(difference[usable], [.025, .975]).tolist() if np.any(usable) else None,
                    valid_replicates=int(usable.sum()))

    subset = [r for r in rows if r["window"] == window]
    by_mu = [bands([r for r in subset if r["friction"] == mu]) for mu in FRICTIONS]
    standardized = []
    for risks in zip(*by_mu):
        point = float(np.mean([r[0] for r in risks])) if all(r[0] is not None for r in risks) else None
        standardized.append((point, np.mean([r[1] for r in risks], axis=0)))
    return {"pooled": estimation(*bands(subset)), "equal_friction_weight": estimation(*standardized),
            "by_friction": {f"{mu:.2f}": estimation(*risk_pair) for mu, risk_pair in zip(FRICTIONS, by_mu)}}


def plot(path, summary):
    fig = Figure(figsize=(10, 4), layout="constrained")
    rescue_ax, size_ax = fig.subplots(1, 2)
    x = np.arange(len(BANDS))
    for j, (window, cells) in enumerate(summary["by_window_and_band"].items()):
        rates = [(r["rescue_risk"] or 0.) * 100 for r in cells.values()]
        counts = [r["entered"] for r in cells.values()]
        label = "1° a <2°" if window == "w1" else "2° a <3°"
        for ax, values, print_labels in ((rescue_ax, rates, [f"{v:.1f}" for v in rates]),
                                         (size_ax, counts, list(map(str, counts)))):
            bars = ax.bar(x + (j - .5) * .34, values, width=.33, label=label)
            ax.bar_label(bars, labels=print_labels, padding=2, fontsize=8)
    for ax in (rescue_ax, size_ax):
        ax.set_xticks(x, ["<0,5 N", "0,5 a <1 N", "≥1 N"])
        ax.margins(y=.23)
        ax.legend()
    rescue_ax.set_ylabel("Rescates por 100 episodios")
    size_ax.set_ylabel("Episodios emparejados")
    fig.savefig(path, dpi=160)


def add_p40_flags(output, rows):
    """Use only the drop status available at observation p+40."""
    for row in rows:
        deadline = int(row["pulse_action"]) + 40
        for arm in ARMS:
            with np.load(output / row[f"trace_{arm}"]) as trace:
                row[f"drop_by_p40_{arm}"] = bool(trace["drop_confirmed_at_frame"][deadline])


def evaluate(output, source, prior, seeds, workers):
    job = partial(run_friction, output, source, prior, seeds)
    if workers == 1:
        results = list(map(job, FRICTIONS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(job, FRICTIONS))
    rows, aligned, scans = [], [], []
    audit = {"identical_cross_friction_initial_observations": 0}
    references = results[0][4]
    with (output / "frames.csv.gz").open("wb") as file:
        for friction_rows, friction_aligned, friction_scan, checked, observations, shard in results:
            rows.extend(friction_rows)
            aligned.extend(friction_aligned)
            scans.extend(friction_scan)
            for key, value in checked.items():
                if key == "archived_replay":
                    audit[key] = value or audit.get(key)
                else:
                    audit[key] = audit.get(key, 0) + value
            for seed in seeds:
                np.testing.assert_array_equal(references[seed], observations[seed])
                audit["identical_cross_friction_initial_observations"] += 1
            with shard.open("rb") as source_file:
                shutil.copyfileobj(source_file, file)
            shard.unlink()
    if rows:
        add_p40_flags(output, rows)
        write_rows(output / "pairs.csv", rows)
    if aligned:
        write_rows(output / "alarm-frames.csv", aligned)
    write_rows(output / "nominal-scan.csv", scans)
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))
    summary = {
        "audit": audit, "seeds": len(seeds), "pairs": len(rows), "nominal_scan_rows": len(scans),
        "by_window_and_band": {window: {band: describe(
            [r for r in rows if r["window"] == window and r["load_band"] == band], len(seeds) * len(FRICTIONS)
        ) for band in BANDS} for window in WINDOWS},
        "by_friction_window_band": {f"{mu:.2f}": {window: {band: describe(
            [r for r in rows if r["friction"] == mu and r["window"] == window and r["load_band"] == band], len(seeds)
        ) for band in BANDS} for window in WINDOWS} for mu in FRICTIONS},
        "rescue_risk_low_minus_high": {window: compare(rows, window, seeds, sample) for window in WINDOWS},
    }
    write_json(output / "summary.json", summary)
    plot(output / "kinematic-window-intervention.png", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/kinematic-window-intervention-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prior = read_json(args.source / "protocol.json")
    if args.smoke:
        with TemporaryDirectory(prefix="kinematic-window-smoke-") as sample:
            summary = evaluate(Path(sample), args.source, prior, SMOKE_SEEDS, args.workers)
            print(f"Smoke passed: {summary['audit']} with {summary['pairs']} pairs", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "environment": ENV_ID, "source": str(args.source), "seeds": SEEDS, "frictions": FRICTIONS, "arms": ARMS,
        "drive": prior["drive"], "shared_correction": prior["shared_correction"], "filter": prior["filter"],
        "routes": prior["routes"], "fixed_alarm_threshold_m_s": FIXED_THRESHOLD,
        "pulse_profile_n": PROFILE, "pulse_direction_world": DIRECTION,
        "selection_frames_inclusive": (FRAMES[0], FRAMES[-1]), "yaw_windows_deg_left_closed": WINDOWS,
        "yaw_rate_window_deg_s_left_closed": (4, 8), "load_band_boundaries_n": (.5, 1.),
        "yaw_reference_frame": PULSE_START_STEP, "step_s": STEP_S, "terminal_frame": STEPS,
        "entry": "First eligible nominal frame per seed, friction, yaw window and load band; alarm not seen through p",
        "timing": "Evaluate gate, yaw, backwards yaw rate and digit peak sum before applying force on action p",
        "estimation": "Outcome for every entered pair, including pairs with no later alarm",
        "primary": "w1 matched low minus high net regrasp benefit, based on confirmed drops by p+40",
        "primary_matching": {"max_yaw_difference_deg": .25, "max_yaw_rate_difference_deg_s": 1.,
                             "max_pulse_action_difference": 2, "script": "analyze_kinematic_load.py"},
        "descriptive_rescue_risk": "Low minus high rescue risk over the full episode in each window",
        "bootstrap": {"unit": "Seed; retaining all selected friction and state rows", "reps": BOOTSTRAP_REPS,
                      "seed": BOOTSTRAP_SEED, "confidence": .95,
                      "standardized_empty_cell": "Omit bootstrap draws without all friction and band cells"},
        "maneuver": {key: prior[key] for key in ("burst_normalized", "standard_burst_frames",
                                                 "minimum_frames_between_starts")},
    })
    summary = evaluate(args.output, args.source, prior, SEEDS, args.workers)
    print(f"Completed kinematic window intervention: {summary['audit']}", flush=True)


if __name__ == "__main__":
    main()
