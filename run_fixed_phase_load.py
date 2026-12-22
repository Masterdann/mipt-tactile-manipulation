"""Replicate the pre-alarm tactile-load comparison at a fixed pulse action."""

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
    FRAME_FIELDS, FRICTIONS, PROFILES, STEP_S, STEPS, Drive, Pulse, controller_from,
    evaluation_start, features_at_alarm, log_trial, matched_reset, read_json, run_episode,
    sensor_groups, verify_archive, verify_pair, write_json, write_rows,
)
from run_selective_alarm_validation import verify_selected
from record_rollout import PULSE_START_STEP

SEEDS = tuple(range(5800, 6056))
SMOKE_SEEDS = (5798, 5799, 5797, 5796)
PULSE_ACTION = 30
OFFSETS = (-5, -4, -3, -2, -1, 0)
LEVELS = ("reference", "rescue", "both_drop", "control", "other")


def cohort(case, alarm, unloading, dropped, treated_drop):
    if case == "control":
        return "control"
    if alarm is None or alarm <= PULSE_ACTION or unloading != 0.:
        return "other"
    if not dropped:
        return "reference"
    return "both_drop" if treated_drop else "rescue"


def run_friction(output, source, prior, seeds, mu):
    gym.register_envs(gymnasium_robotics)
    folder = output / f"mu-{mu:.2f}"
    (folder / "traces").mkdir(parents=True)
    env = gym.make(ENV_ID)
    drive, controller = Drive(**prior["drive"]), controller_from(prior)
    pairs, aligned, initial_states = [], [], {}
    audit = dict(pairs_verified=0, no_alarm_exact=0, archived_replay=None)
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
        with gzip.open(shard, "wt", encoding="utf-8", newline="", compresslevel=3) as file:
            writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
            if mu == FRICTIONS[0]:
                writer.writeheader()
            for index, seed in enumerate(seeds, 1):
                for case, profile in PROFILES.items():
                    pulse = Pulse(DIRECTION, 0., len(profile))
                    trials = {arm: execute(seed, arm, pulse, profile, start=PULSE_ACTION) for arm in ARMS}
                    first, second = trials.values()
                    force = np.zeros(STEPS)
                    force[PULSE_ACTION:PULSE_ACTION + len(profile)] = profile
                    alarm = verify_pair(first, second, force)
                    if alarm is None:
                        verify_selected(first, second)
                    audit["pairs_verified"] += 1
                    audit["no_alarm_exact"] += int(alarm is None)
                    obs = first[0].states[0]
                    np.testing.assert_array_equal(obs, initial_states.setdefault(seed, obs.copy()))
                    features = features_at_alarm(first, alarm)
                    logged = {arm: log_trial(folder, writer, seed, mu, case, arm, pulse, trial, alarm,
                                            start=PULSE_ACTION) for arm, trial in trials.items()}
                    a, b = logged["continue"], logged["intervene"]
                    assert a["pulse_start_action"] == b["pulse_start_action"] == PULSE_ACTION
                    kind = cohort(case, alarm, features["unloading_ratio"], a["dropped"], b["dropped"])
                    base = {
                        "seed": seed, "friction": mu, "condition": case, "cohort": kind,
                        "first_alarm_frame": alarm, "pulse_action": PULSE_ACTION if case != "control" else None,
                        "alarm_latency": alarm - PULSE_ACTION if alarm is not None and case != "control" else None,
                        "yaw_before_pulse_action_deg": float(first[2][PULSE_ACTION]),
                        "yaw_rate_before_pulse_action_deg_s": float(
                            (first[2][PULSE_ACTION] - first[2][PULSE_ACTION - 1]) / STEP_S
                        ),
                    }
                    pair = {**base, **features}
                    for arm, row in logged.items():
                        for key in ("dropped", "first_drop_frame", "recovered_by_deadline", "goal_reached",
                                    "final_yaw_error_deg", "pause_frame", "resume_frame", "trace"):
                            pair[f"{key}_{arm}"] = row[key]
                    peaks = np.asarray(first[1].peaks_trace)
                    for offset in OFFSETS:
                        frame = alarm + offset if alarm is not None else None
                        load = float(np.sum(peaks[frame])) if frame is not None else None
                        pair[f"digit_peak_sum_n_{offset:+d}"] = load
                        if frame is not None:
                            aligned.append({**base, "frame": frame, "offset": offset,
                                            "available": "pre_action_alarm" if offset == 0 else "strict_pre_alarm",
                                            "possibly_pulse_influenced": frame > PULSE_ACTION if case != "control" else None,
                                            "digit_peak_sum_n": load, "delta_v_m_s": first[1].velocity_changes[frame],
                                            "estimated_supports": int(first[1].counts[frame]),
                                            **{f"touch_peak_{digit}_n": float(peaks[frame, d])
                                               for d, digit in enumerate(ACTUATORS)}})
                    pairs.append(pair)
                if index % 32 == 0 or index == len(seeds):
                    print(f"μ={mu:.2f} · {index}/{len(seeds)} seeds", flush=True)
    finally:
        env.close()
    return pairs, aligned, audit, initial_states, shard


def stratify(rows, offset=-1):
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in ("condition", "friction", "alarm_latency"))
        if row["cohort"] in ("rescue", "reference"):
            groups.setdefault(key, {"rescue": [], "reference": []})[row["cohort"]].append(row)
    for cell in groups.values():
        for group, cases in cell.items():
            cell[group] = [(row, row[f"digit_peak_sum_n_{offset:+d}"]) for row in cases]
    return groups


def point_ranks(groups):
    ranks = []
    for group in groups.values():
        reference = np.asarray([value for _, value in group["reference"]])
        for row, value in group["rescue"]:
            n = len(reference)
            lower = int(np.count_nonzero(reference < value))
            equal = int(np.count_nonzero(reference == value))
            greater = n - lower - equal
            keys = ("seed", "condition", "friction", "alarm_latency", "first_alarm_frame", "yaw_before_pulse_action_deg")
            ranks.append({k: row[k] for k in keys} | {
                "digit_peak_sum_n": value, "n_reference": n, "reference_less": lower, "reference_equal": equal,
                "reference_greater": greater, "probability_rescue_load_lower": (greater + .5 * equal) / n if n else None,
            })
    return ranks


def bootstrap(groups, seeds):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))
    weights = np.array([np.bincount(draw, minlength=len(seeds)) for draw in sample])
    index = {seed: i for i, seed in enumerate(seeds)}
    numerator, denominator = np.zeros(BOOTSTRAP_REPS), np.zeros(BOOTSTRAP_REPS)
    for cell in groups.values():
        if not cell["rescue"] or not cell["reference"]:
            continue
        refs, ref_load = zip(*cell["reference"])
        rescue, rescue_load = zip(*cell["rescue"])
        ref_counts = weights[:, [index[row["seed"]] for row in refs]]
        rescue_counts = weights[:, [index[row["seed"]] for row in rescue]]
        diffs = np.asarray(ref_load)[:, None] - np.asarray(rescue_load)[None, :]
        outcome = (diffs > 0) + .5 * (diffs == 0)
        ref_total = ref_counts.sum(axis=1)
        valid = ref_total > 0
        comparisons = (ref_counts[valid] @ outcome) / ref_total[valid, None]
        numerator[valid] += (comparisons * rescue_counts[valid]).sum(axis=1)
        denominator[valid] += rescue_counts[valid].sum(axis=1)
    valid = denominator > 0
    interval = np.quantile(numerator[valid] / denominator[valid], [.025, .975]).tolist() if np.any(valid) else None
    return {"ci_95": interval, "valid_replicates": int(valid.sum()),
            "replicates": BOOTSTRAP_REPS}


def describe(values):
    if not values:
        return {"n": 0}
    p = np.quantile(values, [0, .25, .5, .75, 1])
    return {"n": len(values), **dict(zip(("min", "q1", "median", "q3", "max"), map(float, p)))}


def selection_flow(rows):
    perturbed = [row for row in rows if row["condition"] != "control"]
    no_alarm = [row for row in perturbed if row["first_alarm_frame"] is None]
    pre = [row for row in perturbed if row["first_alarm_frame"] is not None
           and row["first_alarm_frame"] <= PULSE_ACTION]
    eligible = [row for row in perturbed if row["cohort"] in ("reference", "rescue", "both_drop")]
    return {
        "perturbed": len(perturbed), "excluded_no_alarm": len(no_alarm), "excluded_at_or_before_p": len(pre),
        "excluded_postpulse_nonzero_unloading": len(perturbed) - len(no_alarm) - len(pre) - len(eligible),
        "included": len(eligible),
        **{kind: sum(row["cohort"] == kind for row in eligible) for kind in ("reference", "rescue", "both_drop")},
        "reference_dropped_under_intervention": sum(
            row["cohort"] == "reference" and row["dropped_intervene"] for row in eligible
        ),
    }


def summarize(output, rows, audit, seeds):
    counts = {kind: sum(row["cohort"] == kind for row in rows) for kind in LEVELS}
    subsets = {kind: [row for row in rows if row["cohort"] == kind] for kind in LEVELS}
    groups = stratify(rows)
    ranks = point_ranks(groups)
    ordered = [row["probability_rescue_load_lower"] for row in ranks if row["n_reference"]]
    result = {
        "audit": audit, "counts": counts, "primary_offset": -1,
        "flow": selection_flow(rows),
        "flow_by_friction": {f"{mu:.2f}": selection_flow([row for row in rows if row["friction"] == mu])
                             for mu in FRICTIONS},
        "primary": {"probability_rescue_load_lower": float(np.mean(ordered)) if ordered else None,
                    "matched_rescues": len(ordered), "unmatched_rescues": len(ranks) - len(ordered),
                    **bootstrap(groups, seeds)},
        "control": {"alarmed": sum(row["first_alarm_frame"] is not None for row in subsets["control"]),
                    "zero_unloading_alarmed": sum(row["unloading_ratio"] == 0 for row in subsets["control"]),
                    "drops_continue": sum(row["dropped_continue"] for row in subsets["control"]),
                    "drops_intervene": sum(row["dropped_intervene"] for row in subsets["control"])},
        "phase_yaw_deg": {kind: describe([row["yaw_before_pulse_action_deg"] for row in subsets[kind]])
                          for kind in ("reference", "rescue", "both_drop")},
        "descriptive_load_n": {str(offset): {kind: describe([row[f"digit_peak_sum_n_{offset:+d}"] for row in subset
                                                             if row[f"digit_peak_sum_n_{offset:+d}"] is not None])
                                            for kind, subset in subsets.items()}
                               for offset in OFFSETS},
        "strata": [{"condition": k[0], "friction": k[1], "alarm_latency": k[2],
                    "rescue": len(cell["rescue"]), "reference": len(cell["reference"])} for k, cell in groups.items()],
    }
    write_json(output / "summary.json", result)
    if ranks:
        write_rows(output / "rescue-ranks.csv", ranks)
    return result, ranks


def plot(path, summary, ranks):
    fig = Figure(figsize=(10, 4), layout="constrained")
    load, rank = fig.subplots(1, 2)
    for kind, label, color in (("reference", "Continuó y sobrevivió", "#2563eb"), ("rescue", "Rescate", "#b45309")):
        stats = [summary["descriptive_load_n"][str(offset)][kind] for offset in OFFSETS]
        if all(r["n"] for r in stats):
            load.plot(OFFSETS, [r["median"] for r in stats], "o-", color=color, label=label)
            load.fill_between(OFFSETS, [r["q1"] for r in stats], [r["q3"] for r in stats], alpha=.18, color=color)
    load.axvline(-.5, color="#64748b", linestyle=":")
    load.set_xticks(OFFSETS, ["a−5", "a−4", "a−3", "a−2", "a−1", "a"])
    load.set_ylabel("Suma de picos táctiles por dedo (N)")
    if load.lines[:-1]:
        load.legend()
    values = sorted(r["probability_rescue_load_lower"] for r in ranks if r["n_reference"])
    rank.plot(range(1, len(values) + 1), values, "o", color="#b45309")
    rank.axhline(.5, linestyle=":", color="#64748b")
    rank.set(ylim=(-.05, 1.05), xlabel="Rescates ordenados por probabilidad",
             ylabel="Probabilidad de carga menor en a−1")
    fig.savefig(path, dpi=160)


def evaluate(output, source, prior, seeds, workers):
    job = partial(run_friction, output, source, prior, seeds)
    if workers == 1:
        results = list(map(job, FRICTIONS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(job, FRICTIONS))
    rows, aligned = [], []
    audit = dict(pairs_verified=0, no_alarm_exact=0, identical_cross_friction_initial_observations=0, archived_replay=None)
    observations = results[0][3]
    with (output / "frames.csv.gz").open("wb") as file:
        for friction_rows, friction_aligned, checked, initial_states, shard in results:
            rows.extend(friction_rows)
            aligned.extend(friction_aligned)
            audit["pairs_verified"] += checked["pairs_verified"]
            audit["no_alarm_exact"] += checked["no_alarm_exact"]
            audit["archived_replay"] = checked["archived_replay"] or audit["archived_replay"]
            for seed in seeds:
                np.testing.assert_array_equal(observations[seed], initial_states[seed])
                audit["identical_cross_friction_initial_observations"] += 1
            with shard.open("rb") as source_file:
                shutil.copyfileobj(source_file, file)
            shard.unlink()
    write_rows(output / "pairs.csv", rows)
    write_rows(output / "alarm-frames.csv", aligned)
    summary, ranks = summarize(output, rows, audit, seeds)
    plot(output / "fixed-phase-load.png", summary, ranks)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/fixed-phase-load-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prior = read_json(args.source / "protocol.json")
    if args.smoke:
        with TemporaryDirectory(prefix="fixed-phase-load-smoke-") as sample:
            summary = evaluate(Path(sample), args.source, prior, SMOKE_SEEDS, args.workers)
            print(f"Smoke passed: {summary['audit']} {summary['counts']}", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "environment": ENV_ID, "source": str(args.source), "seeds": SEEDS, "frictions": FRICTIONS, "arms": ARMS,
        "drive": prior["drive"], "shared_correction": prior["shared_correction"], "filter": prior["filter"],
        "routes": prior["routes"], "fixed_alarm_threshold_m_s": FIXED_THRESHOLD,
        "pulse_profiles_n": PROFILES, "pulse_direction_world": DIRECTION, "pulse_action": PULSE_ACTION,
        "yaw_reference_frame": PULSE_START_STEP, "step_s": STEP_S, "terminal_frame": STEPS,
        "primary_eligibility": "Perturbed, first alarm strictly after pulse action, exactly zero tactile unloading",
        "primary_measurement": "At a−1, sum of the peak tactile channel on each of five digits",
        "descriptive_offsets": (-5, -4, -3, -2, 0), "offset_zero": "Alarm frame before actuation",
        "primary_compares": "Rescued by intervention versus survived under continue; same profile/friction/alarm latency",
        "primary_statistic": "Mean across matched rescues of probability of lower load, half credit for exact ties",
        "bootstrap": {"unit": "Seed, with all associated rows; comparator distributions recomputed within each stratum",
                      "reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED, "confidence": .95,
                      "empty_stratum": "Rescue not used in that draw when it lacks a sampled comparator"},
        "phase_yaw": "Recorded yaw at observation p before the force; fixed p does not enforce equal yaw",
        "maneuver": {key: prior[key] for key in ("burst_normalized", "standard_burst_frames",
                                                 "minimum_frames_between_starts")},
    })
    summary = evaluate(args.output, args.source, prior, SEEDS, args.workers)
    print(f"Completed fixed-phase load test: {summary['audit']} {summary['primary']}", flush=True)


if __name__ == "__main__":
    main()
