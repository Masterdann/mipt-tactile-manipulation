"""Audit fixed-phase trials and check whether matching the kinematic state changes the result."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from collect_offline import sensor_groups
from record_rollout import CONTACT_GROUPS, ENV_ID, TOUCH_CHANNELS
from tune_turning_a import write_json


def pair_key(row):
    return int(row["seed"]), float(row["friction"]), row["condition"]


def did_drop(row, arm):
    return row[f"dropped_{arm}"] == "True"


def load_comparisons(root, groups):
    with (root / "pairs.csv").open(newline="", encoding="utf-8") as file:
        pairs = list(csv.DictReader(file))
    counts = defaultdict(Counter)
    strata = defaultdict(list)
    for row in pairs:
        seed, friction, profile = pair_key(row)
        start = int(row["pulse_action"]) if profile != "control" else 30
        if start != 30:
            raise ValueError(f"Unexpected pulse frame for seed {seed}: {start}")
        totals = counts[(profile, friction)]
        totals["total_pairs"] += 1
        if not row["first_alarm_frame"]:
            totals["no_alarm"] += 1
            continue
        alarm = int(row["first_alarm_frame"])
        if alarm <= start:
            totals["alarm_at_or_before_pulse"] += 1
            continue
        totals["alarm_after_pulse"] += 1
        if float(row["unloading_ratio"]) != 0:
            totals["nonzero_unloading_after_pulse"] += 1
            continue
        totals["zero_unloading_after_pulse"] += 1
        continued, intervened = did_drop(row, "continue"), did_drop(row, "intervene")
        category = ("both_drop" if intervened else "rescue") if continued else (
            "intervention_only_drop" if intervened else "both_survive"
        )
        totals[category] += 1
        if profile == "control":
            continue
        with np.load(root / row["trace_continue"]) as trace:
            force = trace["applied_force_world_n"][:, 2]
            if np.flatnonzero(force).min() != start or not np.isclose(force.sum() * .04, .64):
                raise ValueError(f"Invalid force schedule for seed {seed}")
            yaw = trace["online_palm_yaw_deg"]
            rate = ((yaw[start] - yaw[start - 1] + 180) % 360 - 180) / .04
            observations = trace["observation"][alarm - 5:alarm + 1, -TOUCH_CHANNELS:]
            load = np.stack([observations[:, groups[finger]].max(axis=1)
                             for finger in CONTACT_GROUPS if finger != "pa"]).sum(axis=0)
        strata[(profile, friction, alarm - start)].append({
            "seed": seed, "category": category, "yaw_deg": yaw[start], "yaw_rate_deg_s": rate, "load_n": load,
        })
    return strata, counts


def concordance(left, right):
    delta = right - left
    return (delta > 0) + .5 * (delta == 0)


def analyze(strata):
    matches, alternatives, common_falls = [], [], []
    missing = 0
    for (profile, friction, latency), rows in sorted(strata.items()):
        survivors = [row for row in rows if row["category"] in ("both_survive", "intervention_only_drop")]
        rescues = [row for row in rows if row["category"] == "rescue"]
        nonrescues = [row for row in rows if row["category"] != "rescue"]
        fell_twice = [row for row in rows if row["category"] == "both_drop"]
        if nonrescues:
            loads = np.stack([row["load_n"] for row in nonrescues])
            alternatives.extend(concordance(rescue["load_n"], loads).mean(axis=0) for rescue in rescues)
        if fell_twice:
            loads = np.stack([row["load_n"] for row in fell_twice])
            common_falls.extend(concordance(rescue["load_n"], loads).mean(axis=0) for rescue in rescues)
        if not survivors:
            missing += len(rescues)
            continue
        angles = np.array([[row["yaw_deg"], row["yaw_rate_deg_s"]] for row in rows])
        indices = {row["seed"]: index for index, row in enumerate(rows)}
        scale = np.subtract(*np.quantile(angles, [.75, .25], axis=0))
        scale = np.where(scale > 0, scale, np.where(np.ptp(angles, axis=0) > 0, np.ptp(angles, axis=0), 1.))
        supported = np.array([indices[row["seed"]] for row in survivors])
        lower, upper = angles[supported].min(axis=0), angles[supported].max(axis=0)
        for rescue in rescues:
            state = angles[indices[rescue["seed"]]]
            distance = np.linalg.norm((angles[supported] - state) / scale, axis=1)
            index = min(range(len(survivors)), key=lambda index: (distance[index], survivors[index]["seed"]))
            other = survivors[index]
            delta = rescue["load_n"][-2] - other["load_n"][-2]
            candidates = np.stack([row["load_n"] for row in survivors])
            matches.append({
                "seed_rescue": rescue["seed"], "seed_neighbor": other["seed"], "profile": profile,
                "friction": friction, "alarm_latency": latency, "survivors_available": len(survivors),
                "yaw_rescue_deg": rescue["yaw_deg"], "yaw_neighbor_deg": other["yaw_deg"],
                "yaw_rate_rescue_deg_s": rescue["yaw_rate_deg_s"], "yaw_rate_neighbor_deg_s": other["yaw_rate_deg_s"],
                "rescue_yaw_within_survivor_range": bool(lower[0] <= state[0] <= upper[0]),
                "rescue_yaw_rate_within_survivor_range": bool(lower[1] <= state[1] <= upper[1]),
                "kinematic_distance_iqr": float(distance[index]),
                "load_rescue_a_minus_1_n": rescue["load_n"][-2], "load_neighbor_a_minus_1_n": other["load_n"][-2],
                "load_delta_rescue_minus_neighbor_n": delta,
                "lower_rescue_indicator_with_half_ties": float(concordance(rescue["load_n"][-2], other["load_n"][-2])),
                "all_survivor_concordance_a_minus_1": float(concordance(rescue["load_n"][-2], candidates[:, -2]).mean()),
            })
    result = {"rescues_without_survivor_match": missing, "matched_rescues": len(matches),
              "nonrescue_matched_rescues": len(alternatives), "common_fall_matched_rescues": len(common_falls)}
    for label, comparators in (("nonrescue", alternatives), ("common_fall", common_falls)):
        if comparators:
            result[f"{label}_concordance_by_frame"] = {
                str(offset): float(value) for offset, value in zip(range(-5, 1), np.stack(comparators).mean(axis=0))
            }
    if not matches:
        return matches, result
    distances = [row["kinematic_distance_iqr"] for row in matches]
    deltas = [row["load_delta_rescue_minus_neighbor_n"] for row in matches]
    return matches, {
        **result,
        "distinct_rescue_seeds": len({row["seed_rescue"] for row in matches}),
        "distinct_neighbor_seeds": len({row["seed_neighbor"] for row in matches}),
        "rescues_within_both_survivor_ranges": sum(row["rescue_yaw_within_survivor_range"]
                                                 and row["rescue_yaw_rate_within_survivor_range"] for row in matches),
        "rescues_within_survivor_yaw_range": sum(row["rescue_yaw_within_survivor_range"] for row in matches),
        "neighbor_concordance_a_minus_1": float(np.mean([row["lower_rescue_indicator_with_half_ties"] for row in matches])),
        "original_concordance_a_minus_1": float(np.mean([row["all_survivor_concordance_a_minus_1"] for row in matches])),
        "median_neighbor_distance_iqr": float(np.median(distances)), "maximum_neighbor_distance_iqr": max(distances),
        "median_load_delta_rescue_minus_neighbor_n": float(np.median(deltas)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/fixed-phase-load-v1"))
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    try:
        groups = sensor_groups(env.unwrapped)
    finally:
        env.close()
    strata, flow = load_comparisons(args.run, groups)
    matches, results = analyze(strata)
    with (args.run / "kinematic-neighbors.csv").open("w", newline="", encoding="utf-8") as file:
        if matches:
            writer = csv.DictWriter(file, fieldnames=matches[0])
            writer.writeheader()
            writer.writerows(matches)
    write_json(args.run / "kinematic-sensitivity.json", {
        **results,
        "eligibility_flow": [{"profile": profile, "friction": mu, **counts}
                             for (profile, mu), counts in sorted(flow.items())],
    })


if __name__ == "__main__":
    main()
