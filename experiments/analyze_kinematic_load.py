"""Estimate the association between pre-pulse tactile load and net regrasp benefit."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from run_closed_loop import BOOTSTRAP_REPS, BOOTSTRAP_SEED
from tune_turning_a import write_json


CALIPERS = (0.25, 1.0, 2.0)
FRICTIONS = (0.65, 1.0, 1.35)


def nearest_compatible_pairs(low, high):
    """Match the maximum number of kinematically compatible rows without reuse."""
    high_state = np.array([row["state"] for row in high])
    if not low or not high:
        return []
    adjacency = []
    for row in low:
        distance = np.abs(high_state - row["state"]) / CALIPERS
        indices = np.flatnonzero((distance <= 1).all(axis=1))
        adjacency.append(sorted(indices, key=lambda j: (distance[j] @ distance[j], high[j]["seed"])))
    matched_high = {}

    def add(i, visited):
        for j in adjacency[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched_high or add(matched_high[j], visited):
                matched_high[j] = i
                return True
        return False

    for i in sorted(range(len(low)), key=lambda i: (len(adjacency[i]), low[i]["seed"])):
        add(i, set())
    return [(low[i], high[j]) for j, i in sorted(matched_high.items())]


def outcome(row):
    continued, intervened = row["drops"]
    return ("rescue" if not intervened else "both_drop") if continued else (
        "intervention_only_drop" if intervened else "both_survive"
    )


def group_summary(rows):
    counts = Counter(outcome(row) for row in rows)
    return {
        "entries": len(rows),
        "seeds": len({row["seed"] for row in rows}),
        "counts": {label: counts[label] for label in ("rescue", "intervention_only_drop", "both_drop", "both_survive")},
        "net_benefit": float(np.mean([row["benefit"] for row in rows])) if rows else None,
        "rescued_fraction": counts["rescue"] / len(rows) if rows else None,
        "median_state": np.median([row["state"] for row in rows], axis=0).tolist() if rows else None,
        "median_load_n": float(np.median([row["load"] for row in rows])) if rows else None,
    }


def bootstrap_difference(groups, seeds):
    """Resample all seeds, keeping fixed matched rows and weighting each friction equally."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))
    idx = {seed: i for i, seed in enumerate(seeds)}
    rates = []
    for low, high in groups:
        if not low or not high:
            return {"contrast": None, "ci_95": None, "valid_replicates": 0}
        for group in (low, high):
            cluster = [idx[row["seed"]] for row in group]
            values = np.bincount(cluster, weights=[row["benefit"] for row in group], minlength=len(seeds))
            counts = np.bincount(cluster, minlength=len(seeds))
            numerator, denominator = values[sample].sum(axis=1), counts[sample].sum(axis=1)
            rates.append(np.divide(numerator, denominator, where=denominator > 0, out=np.full(BOOTSTRAP_REPS, np.nan)))
    difference = np.subtract(rates[::2], rates[1::2]).mean(axis=0)
    valid = np.isfinite(difference)
    point = np.mean([group_summary(lo)["net_benefit"] - group_summary(hi)["net_benefit"] for lo, hi in groups])
    return {"contrast": float(point), "ci_95": np.quantile(difference[valid], [.025, .975]).tolist() if valid.any() else None,
            "valid_replicates": int(valid.sum())}


def verify_flag(text):
    if text not in ("True", "False"):
        raise ValueError(f"Unknown outcome: {text}")
    return text == "True"


def load_data(run):
    with (run / "pairs.csv").open(newline="", encoding="utf-8") as file:
        source = list(csv.DictReader(file))
    rows = []
    for row in source:
        start = int(row["pulse_action"])
        drops = []
        for arm in ("continue", "intervene"):
            if f"drop_by_p40_{arm}" in row:
                drops.append(verify_flag(row[f"drop_by_p40_{arm}"]))
            else:
                with np.load(run / row[f"trace_{arm}"]) as trace:
                    drops.append(bool(trace["drop_confirmed_at_frame"][start + 40]))
        rows.append({
            "seed": int(row["seed"]), "friction": float(row["friction"]), "window": row["window"],
            "band": row["load_band"], "state": np.array([float(row["yaw_p_deg"]), float(row["yaw_rate_p_deg_s"]), start]),
            "load": float(row["digit_peak_sum_n_p"]), "drops": drops, "benefit": int(drops[0]) - int(drops[1]),
        })
    return rows


def compare(rows, seeds):
    summary, matches = {}, []
    for window in dict.fromkeys(row["window"] for row in rows):
        matched_groups, all_groups, by_friction = [], [], {}
        for mu in FRICTIONS:
            cell = [row for row in rows if row["window"] == window and row["friction"] == mu]
            all_levels = {band: [row for row in cell if row["band"] == band] for band in ("low", "mid", "high")}
            low, high = (all_levels[band] for band in ("low", "high"))
            matched = nearest_compatible_pairs(low, high)
            paired_low, paired_high = map(list, zip(*matched)) if matched else ([], [])
            matched_groups.append((paired_low, paired_high))
            all_groups.append((low, high))
            by_friction[f"{mu:.2f}"] = {
                "all_entries": {band: group_summary(group) for band, group in all_levels.items()},
                "matched": {"low": group_summary(paired_low), "high": group_summary(paired_high)},
            }
            for a, b in matched:
                dy, dv, dt = np.abs(a["state"] - b["state"])
                matches.append({
                    "window": window, "friction": mu, "low_seed": a["seed"], "high_seed": b["seed"],
                    "absolute_yaw_difference_deg": dy, "absolute_rate_difference_deg_s": dv,
                    "absolute_pulse_frame_difference": int(dt), "low_load_n": a["load"], "high_load_n": b["load"],
                    "low_outcome": outcome(a), "high_outcome": outcome(b),
                    "low_net_benefit": a["benefit"], "high_net_benefit": b["benefit"],
                })
        summary[window] = {
            "by_friction": by_friction,
            "matched_pairs": sum(len(a) for a, _ in matched_groups),
            "matched_low_minus_high": bootstrap_difference(matched_groups, seeds),
            "all_low_minus_high": bootstrap_difference(all_groups, seeds),
        }
    return summary, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/kinematic-window-intervention-v1"))
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    rows = load_data(args.run)
    summary, matches = compare(rows, protocol["seeds"])
    write_json(args.run / "matched-load-effects.json", {"calipers": CALIPERS, "windows": summary})
    with (args.run / "matched-load-pairs.csv").open("w", newline="", encoding="utf-8") as file:
        if matches:
            writer = csv.DictWriter(file, fieldnames=matches[0])
            writer.writeheader()
            writer.writerows(matches)


if __name__ == "__main__":
    main()
