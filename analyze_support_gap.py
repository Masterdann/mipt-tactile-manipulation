"""Reconstruct the proposed single-frame support gap rule from archived runs."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium_robotics
import mujoco
import numpy as np
from matplotlib.figure import Figure

from record_rollout import MIN_SUPPORTING_FINGERS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS
from run_closed_loop import RECOVERY_SPEED_M_S, RECOVERY_STEPS
from run_pause_regrasp import ACTUATORS

ARMS = ("continue", "intervene", "selective")
NEAR_DEADLINE = tuple(range(RECOVERY_STEPS - 4, RECOVERY_STEPS + 5))


def touch_channels():
    # Read sensor ordering from the installed model. This creates no simulation state.
    path = Path(gymnasium_robotics.__file__).parent / "envs/assets/hand/manipulate_block_touch_sensors.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    names = [model.sensor(i).name for i in range(model.nsensor)]
    digits = [name.split("robot0:TS_", 1)[1][:2] for name in names if "robot0:TS_" in name]
    assert len(digits) == TOUCH_CHANNELS
    return {digit: [i for i, prefix in enumerate(digits) if prefix == digit] for digit in ACTUATORS}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate_pair(source, row, channels):
    a, p = (int(row[key]) for key in ("first_alarm_frame", "pulse_start_action"))
    history_frames = list(range(a - 3, a + 1))
    base = {key: row[key] for key in ("seed", "friction", "condition")}
    base.update(alarm=a, pulse=p, alarm_minus_pulse=a-p)
    archive_states = ("observation", "contact_force_n", "supporting_fingers", "cube_relative_speed_m_s",
                      "stable_grasp", "has_dropped", "drop_confirmed_at_frame", "alarm", "applied_force_world_n")
    traces = {}
    for arm in ARMS:
        with np.load(source / row[f"trace_{arm}"]) as data:
            traces[arm] = {key: data[key] for key in archive_states}
    first, active, selected = (traces[arm] for arm in ARMS)
    for name in ("observation", "contact_force_n", "supporting_fingers", "alarm"):
        np.testing.assert_array_equal(first[name][:a+1], active[name][:a+1], err_msg=name)
    for name in archive_states:
        np.testing.assert_array_equal(selected[name], active[name], err_msg=name)
    for arm in (active, selected):
        np.testing.assert_array_equal(first["applied_force_world_n"], arm["applied_force_world_n"])
    touch = first["observation"][history_frames, -TOUCH_CHANNELS:]
    peaks = np.stack([touch[:, indices].max(axis=1) for indices in channels.values()], axis=1)
    support = peaks >= SUPPORT_THRESHOLD_N
    prior_load = peaks[:3].sum(axis=1)
    strict_digits = support.all(axis=0)
    interior_gap_digits = support[0] & support[-1] & (support[1] | support[2])
    gap_digits = support[-1] & (support[:3].sum(axis=0) >= 2)
    min_load = float(prior_load.min())
    assert np.isclose(min_load, float(row["stable_gate_history_min_load_n"]), rtol=0, atol=1e-12)
    assert min_load >= 1. and strict_digits.sum() == int(row["stable_gate_persistent_fingers"]) < MIN_SUPPORTING_FINGERS
    assert row["selected_arm"] == "intervene"
    strict = bool(min_load >= 1. and strict_digits.sum() >= MIN_SUPPORTING_FINGERS)
    gap = bool(min_load >= 1. and gap_digits.sum() >= MIN_SUPPORTING_FINGERS)
    archive_choice = "continue" if strict or gap else "intervene"
    pair = {**base, "prior_min_load_n": min_load, "strict_support_fingers": int(strict_digits.sum()),
            "one_gap_support_fingers": int(gap_digits.sum()), "strict_allows_omission": strict,
            "interior_gap_support_fingers": int(interior_gap_digits.sum()),
            "interior_gap_allows_omission": bool(interior_gap_digits.sum() >= MIN_SUPPORTING_FINGERS),
            "one_gap_allows_omission": gap, "strict_or_gap_allows_omission": strict or gap,
            "hypothetical_choice": archive_choice}
    tactile_rows = []
    for frame_index, frame in enumerate(history_frames):
        tactile_rows.append({**base, "frame": frame, "offset_from_alarm": frame - a, "offset_from_pulse": frame - p,
                             "digit_peak_sum_n": float(peaks[frame_index].sum()),
                             "estimated_supporting_fingers": int(support[frame_index].sum()),
                             **{f"peak_{d}_n": float(peaks[frame_index, j]) for j, d in enumerate(channels)},
                             **{f"supports_{d}": bool(support[frame_index, j]) for j, d in enumerate(channels)},
                             **{f"strict_{d}": bool(strict_digits[j]) for j, d in enumerate(channels)},
                             **{f"gap_rule_{d}": bool(gap_digits[j]) for j, d in enumerate(channels)},
                             **{f"interior_gap_{d}": bool(interior_gap_digits[j]) for j, d in enumerate(channels)}})
    physical_rows = []
    for arm, trace in traces.items():
        stable = (trace["supporting_fingers"] >= MIN_SUPPORTING_FINGERS) & (
            trace["cube_relative_speed_m_s"] <= RECOVERY_SPEED_M_S)
        np.testing.assert_array_equal(stable, trace["stable_grasp"])
        for offset in NEAR_DEADLINE:
            frame = p + offset
            recent_stable = bool(stable[frame - STABLE_SAMPLES + 1:frame + 1].all())
            report = dict(physical_supporting_fingers=int(trace["supporting_fingers"][frame]),
                          relative_speed_m_s=float(trace["cube_relative_speed_m_s"][frame]),
                          physical_stable=bool(stable[frame]), stable_three_frames=recent_stable,
                          drop_confirmed=bool(trace["drop_confirmed_at_frame"][frame]),
                          physical_recovered=recent_stable and not bool(trace["has_dropped"][frame]))
            physical_rows.append({**base, "arm": arm, "frame": frame, "offset_from_pulse": offset,
                                  "gap_rule_allows_omission": gap, **report})
            if offset == RECOVERY_STEPS:
                pair.update({f"{name}_p12_{arm}": value for name, value in report.items()})
                assert report["physical_recovered"] == (row[f"recovered_by_deadline_{arm}"] == "True")
        dropped = bool(trace["drop_confirmed_at_frame"][-1])
        assert dropped == (row[f"dropped_{arm}"] == "True")
        pair[f"terminal_drop_{arm}"] = dropped
    pair.update(
        hypothetical_rescue_lost=gap and pair["terminal_drop_continue"] and not pair["terminal_drop_intervene"],
        hypothetical_drop_avoided=gap and pair["terminal_drop_intervene"] and not pair["terminal_drop_continue"],
        hypothetical_stability_recovery_lost_p12=(gap and pair["physical_recovered_p12_intervene"]
                                                  and not pair["physical_recovered_p12_continue"]),
        hypothetical_stability_recovery_gained_p12=(gap and pair["physical_recovered_p12_continue"]
                                                    and not pair["physical_recovered_p12_intervene"]),
    )
    return pair, tactile_rows, physical_rows


def describe(rows):
    eligible = [r for r in rows if r["strict_or_gap_allows_omission"]]
    result = {"n": len(rows), "candidate_omissions": len(eligible),
              "candidate_coverage": len(eligible) / len(rows) if rows else None,
              "interior_gap_omissions": sum(r["interior_gap_allows_omission"] for r in rows),
              "archived_rescue_available": sum(r["terminal_drop_continue"] and not r["terminal_drop_intervene"] for r in rows),
              "archived_both_drop": sum(r["terminal_drop_continue"] and r["terminal_drop_intervene"] for r in rows)}
    for key in ("hypothetical_rescue_lost", "hypothetical_drop_avoided", "hypothetical_stability_recovery_lost_p12",
                "hypothetical_stability_recovery_gained_p12"):
        result[key] = sum(r[key] for r in rows)
    result["hypothetical_rescue_lost_seeds"] = sorted({int(r["seed"]) for r in rows if r["hypothetical_rescue_lost"]})
    for subset_name, subset in (("all_outcomes", rows), ("candidate_omission_outcomes", eligible),
                                ("candidate_rejection_outcomes", [r for r in rows if not r["strict_or_gap_allows_omission"]])):
        result[subset_name] = {arm: {k: sum(row[f"{k}_{arm}"] for row in subset) for k in (
            "physical_stable_p12", "stable_three_frames_p12", "physical_recovered_p12",
            "drop_confirmed_p12", "terminal_drop",
        )} for arm in ARMS}
    return result


def plot(path, physical_rows, summary):
    fig = Figure(figsize=(10, 4), layout="constrained")
    outcomes, stability = fig.subplots(1, 2)
    accepted, rejected = summary["candidate_omissions"], summary["n"] - summary["candidate_omissions"]
    bars = outcomes.bar((0, 1, 2), (accepted, rejected, summary["hypothetical_rescue_lost"]),
                        color=("#0f766e", "#64748b", "#b45309"))
    outcomes.bar_label(bars)
    outcomes.set_xticks((0, 1, 2), ["Omisiones\nadicionales", "Intervenciones\nconservadas", "Rescates\nperdidos"])
    outcomes.set_ylabel("Episodios")
    outcomes.margins(y=.16)
    for arm, label, color in (("continue", "Continuar", "#475569"), ("intervene", "Intervenir", "#2563eb")):
        fractions = []
        for offset in NEAR_DEADLINE:
            rows = [r for r in physical_rows if r["arm"] == arm and r["offset_from_pulse"] == offset
                    and r["gap_rule_allows_omission"]]
            fractions.append(100 * sum(r["physical_recovered"] for r in rows) / len(rows) if rows else np.nan)
        stability.plot(NEAR_DEADLINE, fractions, "o-", color=color, label=label)
    stability.axvline(RECOVERY_STEPS, color="#64748b", linestyle=":")
    stability.set_ylabel("Agarre físico recuperado (%)")
    stability.set_xlabel("Cuadros desde el pulso")
    stability.legend()
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/stable-support-gate-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/support-gap-diagnostic-v1"))
    args = parser.parse_args()
    protocol = json.loads((args.source / "protocol.json").read_text())
    assert protocol["selection"]["min_sum_of_digit_peaks_n"] == 1.
    assert protocol["selection"]["support_floor_n"] == SUPPORT_THRESHOLD_N
    assert protocol["selection"]["persistent_fingers"] == MIN_SUPPORTING_FINGERS
    channels = touch_channels()
    pairs, tactile, physical = [], [], []
    with (args.source / "pairs.csv").open(newline="", encoding="utf-8") as file:
        all_rows = list(csv.DictReader(file))
    for row in all_rows:
        if row["condition"] == "control" or not row["stable_gate_history_min_load_n"]:
            continue
        if float(row["stable_gate_history_min_load_n"]) >= 1. and int(row["stable_gate_persistent_fingers"]) < 2:
            pair, tactile_rows, physical_rows = evaluate_pair(args.source, row, channels)
            pairs.append(pair)
            tactile.extend(tactile_rows)
            physical.extend(physical_rows)
    perturbed_alarms = [r for r in all_rows if r["condition"] != "control" and r["first_alarm_frame"]]
    frozen_omissions = sum(r["maneuver_omitted"] == "True" for r in perturbed_alarms)
    summary = describe(pairs)
    report = {
        "source": str(args.source), "perturbed_load_eligible_continuity_rejected": summary,
        "by_condition": {case: describe([r for r in pairs if r["condition"] == case]) for case in ("abrupt", "ramp")},
        "by_friction": {mu: describe([r for r in pairs if r["friction"] == mu]) for mu in sorted({r["friction"] for r in pairs})},
        "perturbed_alarm_coverage": {"alarms": len(perturbed_alarms), "strict_omissions": frozen_omissions,
                                     "strict_or_gap_omissions": frozen_omissions + summary["candidate_omissions"],
                                     "strict_fraction": frozen_omissions / len(perturbed_alarms),
                                     "strict_or_gap_fraction": (frozen_omissions + summary["candidate_omissions"])
                                                              / len(perturbed_alarms)},
        "candidate_rule": "At least two same digits above floor at a, each present in at least two of a-3/a-2/a-1; sum of five peaks >=1 N in each prior frame. OR with frozen strict selector.",
        "interior_gap_sensitivity": "Require same digits at a-3 and a, each present in one or both interior frames.",
        "recovery": "Physical support and relative speed satisfy the archived criterion over three consecutive frames at p+12; same rule at each plotted offset. Drop confirmation is also exported as a separate field.",
        "interpretation": "Descriptive replay; replaces the archived intervention branch with the matched continue branch for newly eligible episodes. No new simulation.",
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "pairs.csv", pairs)
    write_csv(args.output / "tactile-frames.csv", tactile)
    write_csv(args.output / "physical-frames.csv", physical)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot(args.output / "support-gap-diagnostic.png", physical, summary)
    print(json.dumps({"cohort": summary, "overall_coverage": report["perturbed_alarm_coverage"]}, indent=2))


if __name__ == "__main__":
    main()
