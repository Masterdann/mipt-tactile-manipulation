"""Recalibrate a frozen tactile model and compare matched ramps at equal impulse."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from analyze_stable_support_frames import sensor_channels
from run_tactile_feasibility import (
    BOOTS, CONTROL_METRICS, ENV_ID, RATE_TARGET, RNG_SEED, SEED_TARGET, calibrate, decisions,
    export_frames, new_model, opportunities, plot_example, prepare, scores, summarize, tactile_alarm,
)
from tune_turning_a import write_json


CALIBRATION = range(7800, 7928)
TEST = range(8000, 8384)
PROFILES = ("control", "ramp", "ramp12", "ramp20")
COMMON_WINDOW = 24
HISTORICAL_WINDOW = 12


def paired_window_effect(data, alert):
    _, seeds = np.unique(data["seed"], return_inverse=True)
    n = len(np.unique(seeds))
    sample = np.random.default_rng(RNG_SEED).integers(0, n, size=(BOOTS, n))
    eligible = data["target_eligible"]
    possible = opportunities(data)["strict_window"]
    wins = decisions(data, alert)["strict_win"]
    metrics = {
        "eligible_loss_per_episode": (eligible, np.ones_like(eligible)),
        "temporal_opportunity_per_episode": (possible, np.ones_like(eligible)),
        "temporal_opportunity_per_eligible_loss": (possible, eligible),
        "tactile_advance_per_episode": (wins, np.ones_like(eligible)),
        "tactile_advance_per_eligible_loss": (wins, eligible),
    }

    def metric_for_profile(profile, numerator, denominator):
        mask = data["scenario"] == profile
        top = np.bincount(seeds[mask], weights=numerator[mask], minlength=n)
        bot = np.bincount(seeds[mask], weights=denominator[mask], minlength=n)
        sampled_bot = bot[sample].sum(axis=1)
        sampled_rate = np.divide(top[sample].sum(axis=1), sampled_bot, out=np.full(BOOTS, np.nan),
                                 where=sampled_bot > 0)
        return float(top.sum() / bot.sum()), sampled_rate

    contrasts = {}
    for profile in PROFILES[2:]:
        result = {}
        for metric, (numerator, denominator) in metrics.items():
            rate, sampled = metric_for_profile(profile, numerator, denominator)
            reference, reference_sampled = metric_for_profile("ramp", numerator, denominator)
            delta = sampled - reference_sampled
            result[metric] = {"difference": rate - reference,
                              "ci_95": np.quantile(delta[np.isfinite(delta)], [.025, .975]).tolist()}
        contrasts[f"{profile}_minus_ramp"] = result
    by_profile = {case: {key: (bool(eligible[i]), bool(possible[i]), bool(wins[i]))
                         for i, key in enumerate(zip(data["seed"], data["friction"])) if data["scenario"][i] == case}
                  for case in PROFILES[1:]}
    shared = [(left, by_profile["ramp20"][key]) for key, left in by_profile["ramp"].items()
              if left[0] and by_profile["ramp20"][key][0]]
    return {"paired_cluster_bootstrap": contrasts,
            "ramp8_vs_ramp20_with_losses_in_both": {"pairs": len(shared),
                                                   "opportunities": [sum(pair[i][1] for pair in shared) for i in (0, 1)],
                                                   "tactile_advances": [sum(pair[i][2] for pair in shared) for i in (0, 1)]}}


def plot(output, data, tactile, report):
    fig = Figure(figsize=(13.5, 4), layout="constrained")
    window, coverage, lead = fig.subplots(1, 3)
    pos = np.arange(3)
    subsets = [report["by_profile"][key] for key in PROFILES[1:]]
    for offset, key, metric, label, color in (
        (-.17, "opportunities", "strict_window", "Máximo temporal", "#64748b"),
        (.17, "tactile", "strict_win", "MLP táctil congelado", "#0f766e"),
    ):
        bars = window.bar(pos + offset, [100 * cell[key][metric] / cell["eligible_losses"] for cell in subsets],
                          width=.32, label=label, color=color)
        window.bar_label(bars, fmt="%.1f %%")
    window.axhline(20, color="0.5", linestyle=":", label="Criterio del 20 %")
    window.set(xticks=pos, xticklabels=["320 ms", "480 ms", "800 ms"],
               xlabel="Duración de la rampa", ylabel="Porcentaje de pérdidas elegibles", title="Antes de Δv")
    window.margins(y=.16)
    window.legend(fontsize=8, loc="upper right")
    for offset, key, metric, label, color in (
        (-.17, "opportunities", "extra_coverage_window", "Ventana disponible", "#64748b"),
        (.17, "tactile", "extra_coverage", "MLP táctil congelado", "#0f766e"),
    ):
        bars = coverage.bar(pos + offset, [100 * cell[key][metric] / cell["eligible_losses"] for cell in subsets],
                            width=.32, label=label, color=color)
        coverage.bar_label(bars, fmt="%.1f %%")
    coverage.set(xticks=pos, xticklabels=["320 ms", "480 ms", "800 ms"], xlabel="Duración de la rampa",
                 title="Cuando Δv no avisó antes de perder el apoyo")
    coverage.margins(y=.18)
    coverage.legend(fontsize=8, loc="upper left")
    advances = decisions(data, tactile)["strict_win"]
    differences = (data["base"] - tactile)[advances]
    largest = int(differences.max()) if differences.size else 1
    offsets = np.arange(1, largest + 1)
    for case, shift, duration, color in zip(PROFILES[1:], (-.24, 0, .24), (320, 480, 800),
                                              ("#475569", "#2563eb", "#0f766e")):
        counts = [int((advances & (data["scenario"] == case) & (data["base"] - tactile == offset)).sum())
                  for offset in offsets]
        bars = lead.bar(offsets + shift, counts, width=.23, label=f"{duration} ms", color=color)
        lead.bar_label(bars, labels=[str(value) if value else "" for value in counts])
    lead.set(xticks=offsets, xlabel="Cuadros de adelanto frente a Δv (40 ms cada uno)",
             ylabel="Adelantos observados", title="Adelantos del MLP")
    lead.margins(y=.2)
    lead.legend(fontsize=8, loc="best")
    fig.savefig(output / "gradual-tactile-advance.png", dpi=165)


def open_data(path, seeds, groups, target_window=COMMON_WINDOW):
    with np.load(path) as nominal:
        return prepare(dict(nominal), seeds, groups, profiles=PROFILES, target_window=target_window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    parser.add_argument("--data", type=Path, default=Path("runs/gradual-feasibility-data-v1"))
    parser.add_argument("--model", type=Path, default=Path("runs/tactile-feasibility-v1/tactile_mlp.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/gradual-feasibility-v1"))
    args = parser.parse_args()
    checkpoint_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model = new_model()
    model.load_state_dict(state["model"])
    model.eval()
    groups = sensor_channels(ENV_ID)
    if args.phase == "calibrate":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "protocol.json", {
            "data": str(args.data), "model": str(args.model), "model_sha256": checkpoint_hash,
            "calibration_seeds": list(CALIBRATION), "test_seeds": list(TEST), "profiles": PROFILES,
            "common_target_window": COMMON_WINDOW, "historical_target_window": HISTORICAL_WINDOW,
            "primary": "ramp20 versus ramp8, paired by seed and friction; ramp12 descriptive",
            "budgets": CONTROL_METRICS, "threshold_choice": "Maximize useful advances then post-pulse hits "
                                                              "across the three ramps under both budgets",
            "advance_condition_ramp20": {"minimum_fraction": RATE_TARGET, "minimum_distinct_seeds": SEED_TARGET,
                                         "require_pooled_false_alarm_budgets": True},
        })
        data = open_data(args.data / "calibration/nominal.npz", CALIBRATION, groups)
        score = scores(model, data, state["center"], state["scale"])
        tuned = calibrate(data, score)
        tuned["calibration"] = summarize(data, tactile_alarm(data, score, tuned["threshold"]), profiles=PROFILES)
        write_json(args.output / "threshold-before-test.json", tuned)
        print(f"Frozen threshold {tuned['threshold']} within {tuned['budget']}", flush=True)
        return
    protocol = json.loads((args.output / "protocol.json").read_text())
    assert protocol["model_sha256"] == checkpoint_hash
    pretest = json.loads((args.output / "threshold-before-test.json").read_text())
    data = open_data(args.data / "test/nominal.npz", TEST, groups)
    score = scores(model, data, state["center"], state["scale"])
    tactile = tactile_alarm(data, score, pretest["threshold"])
    report = summarize(data, tactile, profiles=PROFILES)
    report.pop("advance_to_control")
    report.update(paired_window_effect(data, tactile))
    primary = report["by_profile"]["ramp20"]
    report["advance_to_control_ramp20"] = (report["budget_passed"] and primary["advance_rate"] >= RATE_TARGET
                                          and primary["advance_seeds"] >= SEED_TARGET)
    controls = data["scenario"] == "control"
    offsets = np.arange(data["loss_onset"].shape[1])[None, :] - data["pulse_start"][controls, None]
    report["control_episodes_with_loss_by_p24"] = int((
        data["loss_onset"][controls] & (offsets > 0) & (offsets <= COMMON_WINDOW)).any(axis=1).sum())
    report["timing_by_ramp"] = {}
    for case, frames in zip(PROFILES[1:], (8, 12, 20)):
        mask = (data["scenario"] == case) & data["target_eligible"]
        event = data["target"][mask] - data["pulse_start"][mask]
        before_loss = mask & (data["base"] >= 0) & (data["base"] < data["target"])
        report["timing_by_ramp"][case] = {
            "median_loss_frames_from_pulse": float(np.median(event)),
            "losses_after_ramp_end": int((event > frames).sum()),
            "reactive_first_alert_before_loss": int(before_loss.sum()),
            "median_reactive_frames_from_pulse_when_before_loss": float(np.median(
                data["base"][before_loss] - data["pulse_start"][before_loss])) if before_loss.any() else None,
        }
    short = open_data(args.data / "test/nominal.npz", TEST, groups, HISTORICAL_WINDOW)
    report["historical_p12_sensitivity"] = summarize(short, tactile, profiles=PROFILES)["by_profile"]
    if not report["budget_passed"]:
        retrospective = calibrate(data, score)["threshold"]
        replay = summarize(data, tactile_alarm(data, score, retrospective), profiles=PROFILES)
        report["retrospective_same_budget"] = {
            "description": "Threshold chosen on test data, descriptive upper bound on pooled advances of this score",
            "tactile": replay["tactile"], "by_profile": {case: row["tactile"] for case, row in replay["by_profile"].items()},
        }
    export_frames(args.output, data, tactile, score)
    plot(args.output, data, tactile, report)
    report["example"] = plot_example(args.output, data, tactile, score, pretest["threshold"])
    write_json(args.output / "summary.json", report)
    print(f"Finished ramp20 comparison: advance to control = {report['advance_to_control_ramp20']}", flush=True)


if __name__ == "__main__":
    main()
