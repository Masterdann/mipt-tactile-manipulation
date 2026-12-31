"""Calibrate and test substitution of Δv alerts on the nominal 800 ms ramp."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from analyze_stable_support_frames import sensor_channels
from collect_reallocated_coverage import PROFILES, SPLITS
from run_fused_coverage import MIN_COVERAGE, MIN_RETENTION, MIN_SEEDS, interval, joint_alarm, late_losses, predict
from run_tactile_feasibility import (
    CONTROL_METRICS, ENV_ID, FIXED_THRESHOLD, STEPS, decisions, first_crossing, opportunities, prepare,
)
from tune_turning_a import write_json


FACTORS = (1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8)
BASE = {"velocity": FIXED_THRESHOLD, "model": None}
METHODS = ("reference", "recalibrated_dv", "joint")


def load_data(root, split, groups):
    with np.load(root / split / "nominal.npz") as archive:
        return prepare(dict(archive), SPLITS[split], groups, profiles=tuple(PROFILES), target_window=24)


def alarms(data, score, settings):
    def cross(signal, threshold):
        if threshold is None:
            return np.full(len(score), -1, dtype=int)
        return first_crossing(data["eligible"] & (signal >= threshold))

    velocity = cross(data["velocity_change"][:, :STEPS], settings["velocity"])
    model = cross(score, settings["model"])
    return joint_alarm(velocity, model), velocity, model


def all_model_crossings(data, score):
    signals = np.where(data["eligible"], score, -np.inf)
    previous_max = np.c_[np.full(len(score), -np.inf), np.maximum.accumulate(signals, axis=1)[:, :-1]]
    records = signals > previous_max
    thresholds = np.unique(signals[records])
    crossings = np.empty((len(thresholds) + 1, len(score)), np.int16)
    for i, mask in enumerate(records):
        frames = np.flatnonzero(mask)
        steps = np.searchsorted(signals[i, frames], thresholds)
        crossings[:-1, i] = np.r_[frames, -1][steps]
    crossings[-1] = -1
    return thresholds.tolist() + [None], crossings


def select(data, score):
    baseline = decisions(data, data["base"])
    useful_reference = baseline["post_pulse_hit_2_5"]
    n_reference = int(useful_reference.sum())
    budgets = {key: int(baseline[key].sum()) for key in CONTROL_METRICS}
    control = data["scenario"] == "control"
    late = late_losses(data)
    thresholds, model_crossings = all_model_crossings(data, score)
    ids = np.arange(len(score))[None, :]
    selected = {name: {"parameters": BASE, "coverage": 0, "feasible_pairs": 0, "pairs_with_new_coverage": 0}
                for name in METHODS[1:]}
    ranks = {name: (0, n_reference, n_reference, -budgets["control_alarm"], -budgets["false_1_5"], 0)
             for name in selected}
    for velocity_threshold in [*(FIXED_THRESHOLD * factor for factor in FACTORS), None]:
        _, velocity, _ = alarms(data, score, {"velocity": velocity_threshold, "model": None})
        combined = joint_alarm(velocity[None, :], model_crossings)
        present = combined >= 0
        out_of_horizon = (present & ~data["loss_within_1_5"][ids, combined]).sum(axis=1)
        controls = present[:, control].sum(axis=1)
        lead = data["target"][None, :] - combined
        useful = (present & data["target_eligible"][None, :] & (combined > data["pulse_start"][None, :])
                  & (lead >= 2) & (lead <= 5))
        retained = useful[:, useful_reference].sum(axis=1)
        late_covered = useful[:, late].sum(axis=1)
        gain = useful.sum(axis=1)
        changed = (combined != data["base"][None, :]).sum(axis=1)
        feasible = ((controls <= budgets["control_alarm"]) & (out_of_horizon <= budgets["false_1_5"])
                    & (retained >= MIN_RETENTION * n_reference))
        for name, mask in (("joint", feasible[:-1]), ("recalibrated_dv", feasible[-1:])):
            possible = np.flatnonzero(mask) if name == "joint" else np.flatnonzero(mask) + len(thresholds) - 1
            result = selected[name]
            result["feasible_pairs"] += len(possible)
            result["pairs_with_new_coverage"] += int((late_covered[possible] > 0).sum())
            for i in possible:
                # The joint arm must actually substitute a reference alarm and use the fitted score.
                if name == "joint" and (not (combined[i] != velocity).any()
                                         or not (baseline["alarm"] & ((combined[i] < 0)
                                                                     | (combined[i] > data["base"]))).any()):
                    continue
                rank = (late_covered[i], gain[i], retained[i], -controls[i], -out_of_horizon[i], -changed[i])
                if rank > ranks[name]:
                    ranks[name] = rank
                    result["parameters"] = {"velocity": velocity_threshold, "model": thresholds[i]}
                    result["coverage"] = int(late_covered[i])
    return {"selected": selected, "budgets": budgets, "model_thresholds_examined": len(thresholds) - 1,
            "velocity_thresholds_examined": len(FACTORS) + 1}


def evaluate(data, alert):
    reference = data["base"]
    baseline, candidate = decisions(data, reference), decisions(data, alert)
    old_hit, new_hit = baseline["post_pulse_hit_2_5"], candidate["post_pulse_hit_2_5"]
    gained, lost = new_hit & ~old_hit, old_hit & ~new_hit
    late = late_losses(data)
    perturbed = data["scenario"] == "ramp20"
    retained = int((old_hit & new_hit).sum())
    budgets = {key: {method: int(metrics[key].sum()) for method, metrics in (("reference", baseline), ("rule", candidate))}
               for key in CONTROL_METRICS}
    net = gained.astype(int) - lost
    net_ci = interval({"seed": data["seed"][perturbed]}, net[perturbed])
    windows = opportunities(data)["extra_coverage_window"]
    new_late = int(candidate["extra_coverage"].sum())
    n_seeds = len(np.unique(data["seed"][candidate["extra_coverage"]]))
    retention = retained / int(old_hit.sum()) if old_hit.any() else None
    budget_pass = all(counts["rule"] <= counts["reference"] for counts in budgets.values())
    coverage = new_late / int(late.sum()) if late.any() else None
    return {
        "budgets": budgets, "budget_passed": budget_pass, "late_losses": int(late.sum()),
        "opportunity_windows": int(windows.sum()), "late_covered": new_late, "late_coverage_rate": coverage,
        "late_coverage_seeds": n_seeds, "baseline_useful": int(old_hit.sum()), "rule_useful": int(new_hit.sum()),
        "useful_retained": retained, "retention": retention, "useful_gained": int(gained.sum()),
        "useful_lost": int(lost.sum()), "net_gain_pp": 100 * float(net[perturbed].mean()),
        "net_gain_ci_95_pp": [100 * value for value in net_ci],
        "decisions_changed": int((alert != reference).sum()),
        "alarms_added": int(((reference < 0) & (alert >= 0)).sum()),
        "alarms_removed": int(((reference >= 0) & (alert < 0)).sum()),
        "control_alarms_added": int((candidate["control_alarm"] & ~baseline["control_alarm"]).sum()),
        "control_alarms_removed": int((baseline["control_alarm"] & ~candidate["control_alarm"]).sum()),
        "alarms_moved_earlier": int(((alert >= 0) & (reference >= 0) & (alert < reference)).sum()),
        "alarms_moved_later": int(((alert >= 0) & (reference >= 0) & (alert > reference)).sum()),
        "gained_by_lead": {str(n): int((gained & (data["target"] - alert == n)).sum()) for n in range(2, 6)},
        "lost_by_lead": {str(n): int((lost & (data["target"] - reference == n)).sum()) for n in range(2, 6)},
        "advance_to_control": bool(budget_pass and retention is not None and retention >= MIN_RETENTION
                                   and coverage is not None and coverage >= MIN_COVERAGE and n_seeds >= MIN_SEEDS
                                   and net_ci[0] > 0),
    }


def export(output, data, score, predictions, *, extra_frame_columns=None):
    methods = tuple(predictions)
    extra_frame_columns = extra_frame_columns or {}
    flags = {name: decisions(data, result[0]) for name, result in predictions.items()}
    late = late_losses(data)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as file, gzip.open(
        output / "frames.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=3
    ) as archive:
        writer, frames = csv.writer(file), csv.writer(archive)
        common = ("seed", "friction", "profile", "pulse", "loss")
        writer.writerow([*common, "late_loss", *(f"{name}_{field}" for name in methods for field in
                         ("alarm", "dv_crossing", "model_crossing", "useful", "late_covered", "false_1_5"))])
        frames.writerow([*common, "frame", "offset_from_pulse", "available", "physical_fingers", "loss_onset",
                         "speed_m_s", "delta_v_m_s", "fused_score", *(f"{name}_alarm" for name in methods),
                         *extra_frame_columns])
        for i, key in enumerate(zip(data["seed"], data["friction"], data["scenario"], data["pulse_start"],
                                    data["target"])):
            writer.writerow([*key, late[i], *(v for name in methods for v in (
                *(array[i] for array in predictions[name]), flags[name]["post_pulse_hit_2_5"][i],
                flags[name]["extra_coverage"][i], flags[name]["false_1_5"][i],
            ))])
            for frame in range(STEPS + 1):
                active = frame < STEPS
                frames.writerow([
                    *key, frame, frame - key[3], active and data["eligible"][i, frame],
                    data["physical_count"][i, frame], data["loss_onset"][i, frame],
                    data["relative_speed"][i, frame] if active else None,
                    data["velocity_change"][i, frame] if active else None, score[i, frame] if active else None,
                    *(predictions[name][0][i] == frame for name in methods),
                    *(column[i, frame] if active else None for column in extra_frame_columns.values()),
                ])
    with (output / "alert-changes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*common, "method", "reference_alarm", "replacement_alarm", "replacement_dv_crossing",
                         "replacement_model_crossing", "reference_useful", "replacement_useful",
                         "late_covered", "reference_false_1_5", "replacement_false_1_5"])
        baseline = predictions["reference"][0]
        for name in methods[1:]:
            alert, velocity, model = predictions[name]
            for i in np.flatnonzero(alert != baseline):
                writer.writerow([
                    data["seed"][i], data["friction"][i], data["scenario"][i], data["pulse_start"][i],
                    data["target"][i], name, baseline[i], alert[i], velocity[i], model[i],
                    flags["reference"]["post_pulse_hit_2_5"][i], flags[name]["post_pulse_hit_2_5"][i],
                    flags[name]["extra_coverage"][i], flags["reference"]["false_1_5"][i], flags[name]["false_1_5"][i],
                ])


def plot(output, reports, *, alternatives=("recalibrated_dv", "joint"),
         labels=("Δv recalibrado", "Regla conjunta"), filename="alarm-substitution-by-frame.png"):
    fig = Figure(figsize=(10.5, 4), layout="constrained")
    changes, budgets = fig.subplots(1, 2)
    leads = np.arange(2, 6)
    methods = ("reference", *alternatives)
    for shift, (name, label, color) in zip((-.17, .17), zip(alternatives, labels,
                                                          ("#2563eb", "#0f766e"))):
        gains = [reports[name]["gained_by_lead"][str(lead)] for lead in leads]
        losses = [-reports[name]["lost_by_lead"][str(lead)] for lead in leads]
        bars = changes.bar(leads + shift, gains, width=.32, color=color, label=label)
        changes.bar_label(bars)
        bars = changes.bar(leads + shift, losses, width=.32, color=color, alpha=.66)
        changes.bar_label(bars, labels=[str(abs(n)) if n else "" for n in losses])
    changes.axhline(0, color="0.5")
    changes.set(xticks=leads, xlabel="Cuadros de aviso antes de la pérdida", ylabel="Avisos ganados (+) y perdidos (−)")
    changes.yaxis.set_major_locator(MaxNLocator(integer=True))
    changes.legend(fontsize=8, loc="best")
    for shift, name, label, color in zip((-.24, 0, .24), methods, ("Δv actual", *labels),
                                        ("#475569", "#2563eb", "#0f766e")):
        values = [reports[name]["budgets"][key]["rule"] for key in CONTROL_METRICS]
        bars = budgets.bar(np.arange(2) + shift, values, width=.22, label=label, color=color)
        budgets.bar_label(bars)
    budgets.set(xticks=(0, 1), xticklabels=("Fuera de horizonte", "Controles"), ylabel="Alarmas")
    budgets.margins(y=.18)
    budgets.legend(fontsize=8, loc="upper right")
    fig.savefig(output / filename, dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    parser.add_argument("--data", type=Path, default=Path("runs/reallocated-coverage-data-v1"))
    parser.add_argument("--model", type=Path, default=Path("runs/fused-coverage-v1/fused.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/reallocated-coverage-v1"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    groups = sensor_channels(ENV_ID)
    frozen_path = args.output / "thresholds-before-test.json"
    if args.phase == "calibrate":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "protocol.json", {
            "seeds": {split: list(seeds) for split, seeds in SPLITS.items()}, "profiles": PROFILES,
            "model": str(args.model), "model_sha256": digest, "velocity_multipliers": FACTORS,
            "retention": MIN_RETENTION, "target_coverage": MIN_COVERAGE, "minimum_distinct_seeds": MIN_SEEDS,
            "enforce_both_observed_budgets": True, "loss_window": 24, "alarm_lead": [2, 5],
        })
        data = load_data(args.data, "calibration", groups)
        score = predict(data, "fused", state)
        report = select(data, score)
        for record in report["selected"].values():
            record["calibration"] = evaluate(data, alarms(data, score, record["parameters"])[0])
        write_json(frozen_path, report)
        print({name: row["parameters"] for name, row in report["selected"].items()}, flush=True)
        return
    protocol = json.loads((args.output / "protocol.json").read_text())
    assert protocol["model_sha256"] == digest
    frozen = json.loads(frozen_path.read_text())
    data = load_data(args.data, "test", groups)
    score = predict(data, "fused", state)
    settings = {"reference": BASE, **{name: row["parameters"] for name, row in frozen["selected"].items()}}
    predictions = {name: alarms(data, score, setting) for name, setting in settings.items()}
    np.testing.assert_array_equal(predictions["reference"][0], data["base"])
    reports = {name: evaluate(data, result[0]) for name, result in predictions.items()}
    calibrated_hit = decisions(data, predictions["recalibrated_dv"][0])["post_pulse_hit_2_5"]
    joint_hit = decisions(data, predictions["joint"][0])["post_pulse_hit_2_5"]
    perturbed = data["scenario"] == "ramp20"
    delta = (joint_hit.astype(int) - calibrated_hit)[perturbed]
    hindsight = select(data, score)
    for name, row in hindsight["selected"].items():
        row["test_replay"] = evaluate(data, alarms(data, score, row["parameters"])[0])
    export(args.output, data, score, predictions)
    plot(args.output, reports)
    write_json(args.output / "summary.json", {
        "frozen_comparison": reports, "retrospective_same_budget": hindsight,
        "joint_vs_recalibrated_dv": {
            "useful_gained": int((delta > 0).sum()), "useful_lost": int((delta < 0).sum()),
            "net_gain_pp": 100 * float(delta.mean()),
            "net_gain_ci_95_pp": [100 * value for value in interval({"seed": data["seed"][perturbed]}, delta)],
        },
        "retrospective_note": "Test-aware optimization, descriptive only. Frozen settings are unchanged.",
    })
    print(f"Advance to control: {reports['joint']['advance_to_control']}", flush=True)


if __name__ == "__main__":
    main()
