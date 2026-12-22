"""Validate a single-frame tolerance in the first-alarm tactile support gate."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from run_selective_alarm_validation import METRICS, upper_binomial_95
from run_stable_support_gate import (
    BOOTSTRAP_REPS, BOOTSTRAP_SEED, FRICTIONS, MAX_UPPER_HARM, MIN_LOAD_N, MIN_SAVINGS,
    MIN_SUPPORTING_FINGERS, SUPPORT_THRESHOLD_N, TACTILE_HISTORY, SelectiveDoseController,
    evaluate, protocol, read_json, stable_gate_features, write_json,
)


SEEDS = tuple(range(7000, 7384))
SMOKE_SEEDS = (6998, 6999)


def gap_features(history):
    features = stable_gate_features(history)
    supported = history >= SUPPORT_THRESHOLD_N
    with_gap = int((supported[-1] & (supported[:-1].sum(axis=0) >= TACTILE_HISTORY - 1)).sum())
    return {
        **features,
        "gap_gate_persistent_fingers": with_gap,
        "gap_gate_allows_omission": features["stable_gate_history_min_load_n"] >= MIN_LOAD_N
                                   and with_gap >= MIN_SUPPORTING_FINGERS,
    }


class BriefGapController(SelectiveDoseController):
    def should_intervene(self, history):
        self.gate_features = gap_features(history)
        return not self.gate_features["gap_gate_allows_omission"]


def choose_gap(episode, alarm):
    if alarm is None:
        return "continue", dict.fromkeys(gap_features(np.zeros((TACTILE_HISTORY + 1, 5))))
    _, agent, _ = episode
    features = gap_features(np.asarray(agent.peaks_trace[alarm - TACTILE_HISTORY:alarm + 1]))
    return ("continue" if features["gap_gate_allows_omission"] else "intervene"), features


def write_comparisons(output, seeds):
    with (output / "pairs.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        alarm = bool(row["first_alarm_frame"])
        strict = "continue" if not alarm or row["stable_gate_allows_omission"] == "True" else "intervene"
        row["strict_selected_arm"] = strict
        row["maneuver_omitted_strict"] = alarm and strict == "continue"
        row["additional_omission"] = row["maneuver_omitted"] == "True" and strict == "intervene"
        assert row["stable_gate_allows_omission"] != "True" or row["maneuver_omitted"] == "True"
        for metric in METRICS:
            row[f"{metric}_strict"] = row[f"{metric}_{strict}"]
    with (output / "comparisons.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    seed_index = {seed: i for i, seed in enumerate(seeds)}
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))

    def summarize(entries):
        ids = np.array([seed_index[int(row["seed"])] for row in entries])
        counts = np.bincount(ids, minlength=len(seeds))[sample].sum(axis=1)
        alarmed = np.array([bool(row["first_alarm_frame"]) for row in entries])
        alarm_counts = np.bincount(ids, weights=alarmed, minlength=len(seeds))[sample].sum(axis=1)
        valid = counts > 0

        def bools(key):
            return np.array([row[key] == "True" or row[key] is True for row in entries])

        def interval(delta, denominator, mask):
            numerator = np.bincount(ids, weights=delta, minlength=len(seeds))[sample].sum(axis=1)
            return np.quantile(numerator[mask] / denominator[mask], [.025, .975]).tolist() if mask.any() else None

        omitted, strict_omitted = bools("maneuver_omitted"), bools("maneuver_omitted_strict")
        additional = bools("additional_omission")
        result = {
            "trials": len(entries), "alarms": int(alarmed.sum()),
            "omissions": {"strict": int(strict_omitted.sum()), "candidate": int(omitted.sum())},
            "additional_omissions": int(additional.sum()),
            "additional_omission_rate_ci_95": interval(additional, alarm_counts, alarm_counts > 0),
        }
        for metric in ("dropped", "recovered_by_deadline", "goal_reached", "recovery_and_goal"):
            flags = {arm: bools(f"{metric}_{arm}") for arm in ("continue", "intervene", "strict", "selective")}
            result[metric] = {"counts": {arm: int(values.sum()) for arm, values in flags.items()}}
            for arm in ("strict", "intervene"):
                new = flags["selective"] & ~flags[arm]
                lost = flags[arm] & ~flags["selective"]
                result[metric][f"vs_{arm}"] = {
                    "new": int(new.sum()), "lost": int(lost.sum()),
                    "delta_ci_95": interval(new.astype(int) - lost, counts, valid),
                }
                if metric == "dropped":
                    harmed = len(set(ids[new]))
                    result[metric][f"vs_{arm}"].update(
                        harmful_seeds=harmed, upper_one_sided_95_harm_seed=upper_binomial_95(harmed, len(seeds)),
                    )
        return result

    perturbed = [row for row in rows if row["condition"] != "control"]
    result = summarize(perturbed)
    decisions = {"additional_savings": result["additional_omissions"] > 0,
                 "historical_20_percent_savings": bool(result["alarms"])
                 and result["omissions"]["candidate"] / result["alarms"] >= MIN_SAVINGS}
    for arm in ("strict", "intervene"):
        drops = result["dropped"][f"vs_{arm}"]
        stability = result["recovered_by_deadline"][f"vs_{arm}"]
        decisions[f"no_extra_drop_vs_{arm}"] = drops["new"] == 0
        decisions[f"harm_bound_vs_{arm}"] = drops["upper_one_sided_95_harm_seed"] <= MAX_UPPER_HARM
        decisions[f"no_observed_net_stability_loss_vs_{arm}"] = stability["new"] >= stability["lost"]
    decisions["advance_candidate"] = all(value for key, value in decisions.items()
                                         if key != "historical_20_percent_savings")
    return {"perturbed": result, "by_condition": {case: summarize([r for r in rows if r["condition"] == case])
                                                   for case in ("control", "abrupt", "ramp")}, "decision": decisions}


def run(output, source, prior, seeds, workers):
    design = protocol(source, prior, seeds)
    design["selection"].update(
        max_pre_alarm_gap_frames=1, strict_comparator="Exact branch chosen by the continuous four-frame gate",
        rule="Same pre-alarm load, at least two of the same fingers supported at a, each supported "
             "in at least two of the three pre-alarm frames. One decision at the first alarm.",
    )
    design["primary"].update(
        stability="Three consecutive stable frames ending at p+12 (480 ms). Require no observed net loss vs both references.",
        decision="Require more omissions than strict, zero new terminal drops "
                 "and the 2% seed harm bound, and no observed net stability loss vs strict and always regrasp.",
        historical_20_percent_savings="Descriptive threshold carried forward from the strict gate trial",
        horizon_frames=12,
    )
    write_json(output / "protocol.json", design)
    report = evaluate(output, source, prior, seeds, workers, selective_class=BriefGapController, choose=choose_gap)
    report["gap_validation"] = write_comparisons(output, seeds)
    write_json(output / "summary.json", report)
    print(f"Completed matched brief-gap validation: {output} · {report['gap_validation']['decision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/support-gap-gate-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    prior = read_json(args.source / "protocol.json")
    if args.smoke:
        with TemporaryDirectory(prefix="support-gap-smoke-") as sample:
            run(Path(sample), args.source, prior, SMOKE_SEEDS, args.workers)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.output, args.source, prior, SEEDS, args.workers)


if __name__ == "__main__":
    main()
