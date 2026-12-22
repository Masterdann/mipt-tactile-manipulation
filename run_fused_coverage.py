"""Fit and test additive tactile and kinematic alerts under the existing Δv budget."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn

from analyze_stable_support_frames import sensor_channels
from run_gradual_feasibility import COMMON_WINDOW, PROFILES, open_data
from run_tactile_feasibility import (
    BOOTS, CONTROL_METRICS, ENV_ID, FIXED_THRESHOLD, FRAME, HISTORY, RNG_SEED, STEPS,
    decisions, first_crossing, opportunities,
)
from tune_turning_a import write_json


DEV = (range(7800, 7928), range(8000, 8384))
CAL = range(8400, 8528)
TEST = range(8600, 8984)
MODELS = ("fused", "kinematic")
MIN_RETENTION, MIN_COVERAGE, MIN_SEEDS = .95, .20, 6


def features(data, model):
    motion = np.stack([data[key][:, :STEPS] for key in ("relative_speed", "velocity_change")], axis=2)
    motion = np.log1p(100 * np.nan_to_num(motion, nan=0.0))
    padded = np.pad(motion, ((0, 0), (HISTORY - 1, 0), (0, 0)), mode="edge")
    past = np.concatenate([padded[:, i:i + STEPS] for i in range(HISTORY)], axis=2).astype(np.float32)
    return np.concatenate((data["features"], past), axis=2) if model == "fused" else past


def late_losses(data):
    return data["target_eligible"] & ((data["base"] < 0) | (data["base"] >= data["target"]))


def new_model(width):
    return nn.Sequential(nn.Linear(width, 24), nn.ReLU(), nn.Linear(24, 1))


def fit(development, model, *, feature_fn=features):
    torch.manual_seed(RNG_SEED)
    inputs, targets = [], []
    for data in development:
        before_base = (data["base"][:, None] < 0) | (FRAME < data["base"][:, None])
        mask = data["eligible"] & before_base
        lead = data["target"][:, None] - FRAME
        positive = late_losses(data)[:, None] & (FRAME > data["pulse_start"][:, None]) & (lead >= 2) & (lead <= 5)
        inputs.append(feature_fn(data, model)[mask])
        targets.append(positive[mask])
    inputs = torch.from_numpy(np.concatenate(inputs))
    target = torch.from_numpy(np.concatenate(targets).astype(np.float32))
    center, scale = inputs.mean(dim=0), inputs.std(dim=0).clamp(min=.01)
    inputs = (inputs - center) / scale
    network = new_model(inputs.shape[1])
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002)
    positive = target.mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - positive) / positive)
    for _ in range(12):
        for indices in torch.randperm(len(inputs)).split(512):
            optimizer.zero_grad()
            loss_fn(network(inputs[indices]).squeeze(-1), target[indices]).backward()
            optimizer.step()
    return {"model": network.state_dict(), "center": center, "scale": scale,
            "training_frames": len(inputs), "positive_frames": int(target.sum())}


def predict(data, model, state, *, feature_fn=features):
    network = new_model(len(state["center"]))
    network.load_state_dict(state["model"])
    network.eval()
    with torch.inference_mode():
        inputs = (torch.from_numpy(feature_fn(data, model)) - state["center"]) / state["scale"]
        return torch.sigmoid(network(inputs)).squeeze(-1).numpy()


def joint_alarm(base, predictor):
    return np.where((predictor >= 0) & ((base < 0) | (predictor < base)), predictor, base)


def alarm_at(data, score, threshold):
    if threshold is None:
        return np.full(len(score), -1, dtype=int)
    return first_crossing(data["eligible"] & (score >= threshold))


def select_threshold(data, score, *, min_retention=MIN_RETENTION):
    base = decisions(data, data["base"])
    budget = {metric: int(base[metric].sum()) for metric in CONTROL_METRICS}
    existing = base["post_pulse_hit_2_5"]
    primary = data["scenario"] == "ramp20"
    eligible_scores = np.where(data["eligible"], score, -np.inf)
    running_max = np.maximum.accumulate(eligible_scores, axis=1)
    records = eligible_scores > np.c_[np.full(len(score), -np.inf), running_max[:, :-1]]
    thresholds = np.unique(eligible_scores[records])
    sent = existing.sum()
    best_threshold = None
    best = (0, 0, int(sent), 0, float("inf"))
    feasible = 1
    for threshold in thresholds:
        model = first_crossing(eligible_scores >= threshold)
        alarm = joint_alarm(data["base"], model)
        result = decisions(data, alarm)
        if any(result[key].sum() > budget[key] for key in CONTROL_METRICS):
            continue
        kept = int((existing & result["post_pulse_hit_2_5"]).sum())
        if kept < min_retention * sent:
            continue
        feasible += 1
        extra = result["extra_coverage"]
        rank = (int((extra & primary).sum()), int(extra.sum()), kept,
                -int((alarm != data["base"]).sum()), float(threshold))
        if rank > best:
            best, best_threshold = rank, float(threshold)
    return {"threshold": best_threshold, "budget": budget, "thresholds_examined": len(thresholds) + 1,
            "feasible_thresholds": feasible}


def interval(data, vector):
    _, seeds = np.unique(data["seed"], return_inverse=True)
    n = len(np.unique(seeds))
    draws = np.random.default_rng(RNG_SEED).integers(0, n, size=(BOOTS, n))
    num = np.bincount(seeds, weights=vector, minlength=n)[draws].sum(axis=1)
    den = np.bincount(seeds, minlength=n)[draws].sum(axis=1)
    return np.quantile(num / den, [.025, .975]).tolist()


def evaluate(data, predictor):
    reference = data["base"]
    joint = joint_alarm(reference, predictor)
    base, candidate = decisions(data, reference), decisions(data, joint)
    baseline_hits, joint_hits = base["post_pulse_hit_2_5"], candidate["post_pulse_hit_2_5"]
    late = late_losses(data)
    windows = opportunities(data)["extra_coverage_window"]
    changes = joint != reference
    gains, losses = joint_hits & ~baseline_hits, baseline_hits & ~joint_hits

    def counts(mask):
        n_late = int((mask & late).sum())
        extra = mask & candidate["extra_coverage"]
        baseline = int((mask & baseline_hits).sum())
        kept = int((mask & baseline_hits & joint_hits).sum())
        return {
            "episodes": int(mask.sum()), "eligible_late_losses": n_late,
            "late_losses_with_timing_window": int((mask & windows).sum()),
            "new_late_coverage": int(extra.sum()), "late_coverage_rate": int(extra.sum()) / n_late if n_late else None,
            "new_late_coverage_seeds": len(np.unique(data["seed"][extra])),
            "decision_changed": int((mask & changes).sum()),
            "baseline_hit": baseline, "joint_hit": int((mask & joint_hits).sum()), "baseline_hits_retained": kept,
            "retention": kept / baseline if baseline else None,
            "useful_gains": int((mask & gains).sum()), "useful_losses": int((mask & losses).sum()),
            "budgets": {metric: {"baseline": int((mask & base[metric]).sum()),
                                 "joint": int((mask & candidate[metric]).sum())} for metric in CONTROL_METRICS},
            "control_added": int((mask & candidate["control_alarm"] & ~base["control_alarm"]).sum()),
            "control_alarm_moved_earlier": int((mask & base["control_alarm"] & changes).sum()),
            "predictor_crossed": int((mask & (predictor >= 0)).sum()),
            "predictor_crossed_at_or_after_baseline": int((mask & (reference >= 0) & (predictor >= reference)).sum()),
            "early_or_at_pulse_perturbed": int((mask & candidate["before_or_at_pulse"]).sum()),
        }

    report = counts(np.ones(len(joint), bool))
    delta = gains.astype(int) - losses
    perturbed = data["scenario"] != "control"
    report["net_useful_gain_per_perturbed_episode"] = float(delta[perturbed].mean())
    report["net_useful_gain_ci_95"] = interval({"seed": data["seed"][perturbed]}, delta[perturbed])
    report["by_profile"] = {case: counts(data["scenario"] == case) for case in PROFILES}
    report["budget_passed"] = all(pair["joint"] <= pair["baseline"] for pair in report["budgets"].values())
    primary = report["by_profile"]["ramp20"]
    report["advance_to_control"] = (
        report["budget_passed"] and report["retention"] >= MIN_RETENTION and report["net_useful_gain_ci_95"][0] > 0
        and primary["late_coverage_rate"] >= MIN_COVERAGE and primary["new_late_coverage_seeds"] >= MIN_SEEDS
    )
    report["late_coverage_by_lead"] = {str(lead): int((candidate["extra_coverage"] &
                                                      (data["target"] - joint == lead)).sum()) for lead in range(2, 6)}
    return report, joint


def export(output, data, model_results):
    evaluations = {m: decisions(data, result[1]) for m, result in model_results.items()}
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as episodes, gzip.open(
        output / "frames.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=3
    ) as traces:
        episode_writer, frame_writer = csv.writer(episodes), csv.writer(traces)
        common = ("seed", "friction", "profile", "pulse", "loss")
        episode_writer.writerow([*common, "late_loss", "reactive_alarm",
                                 *(f"{m}_{f}" for m in MODELS for f in ("model_alarm", "joint_alarm", "new_late_coverage"))])
        frame_writer.writerow([*common, "frame", "offset_from_pulse", "available", "physical_fingers", "loss_onset",
                               "speed_m_s", "delta_v_m_s", "reactive_alarm",
                               *(f"{m}_{f}" for m in MODELS for f in ("score", "model_alarm", "joint_alarm"))])
        late = late_losses(data)
        for i, index in enumerate(zip(data["seed"], data["friction"], data["scenario"], data["pulse_start"], data["target"])):
            episode_writer.writerow([*index, late[i], data["base"][i], *(
                value for model in MODELS for value in (model_results[model][0][i], model_results[model][1][i],
                                                         evaluations[model]["extra_coverage"][i]))])
            for frame in range(STEPS + 1):
                active = frame < STEPS
                frame_writer.writerow([
                    *index, frame, frame - index[3], active and data["eligible"][i, frame],
                    data["physical_count"][i, frame], data["loss_onset"][i, frame],
                    data["relative_speed"][i, frame] if active else None,
                    data["velocity_change"][i, frame] if active else None, data["base"][i] == frame,
                    *(value for model in MODELS for value in (
                        model_results[model][2][i, frame] if active else None, model_results[model][0][i] == frame,
                        model_results[model][1][i] == frame)),
                ])


def plot(output, reports):
    figure = Figure(figsize=(10.5, 4), layout="constrained")
    left, right = figure.subplots(1, 2)
    x = np.arange(3)
    fused = reports["fused"]["by_profile"]
    for shift, (name, label, color) in zip((-.23, 0, .23), (
        (None, "Ventana disponible", "#64748b"), ("fused", "Δv + tacto y cinemática", "#0f766e"),
        ("kinematic", "Δv + cinemática", "#2563eb"),
    )):
        values = [(fused[p]["late_losses_with_timing_window"] if name is None
                   else reports[name]["by_profile"][p]["new_late_coverage"]) for p in PROFILES[1:]]
        bars = left.bar(x + shift, values, width=.22, label=label, color=color)
        left.bar_label(bars)
    left.set(xticks=x, xticklabels=["320 ms", "480 ms", "800 ms"], ylabel="Pérdidas tardías", title="Cobertura complementaria")
    left.margins(y=.18)
    left.legend(fontsize=8, loc="upper left")
    leads = np.arange(2, 6)
    for shift, (values_by_lead, color, label) in zip((-.23, 0, .23), (
        (reports["fused"]["late_coverage_by_lead"], "#0f766e", "Tacto y cinemática"),
        (reports["kinematic"]["late_coverage_by_lead"], "#2563eb", "Solo cinemática"),
        (reports["fused"]["retrospective_same_budget"]["late_coverage_by_lead"], "#64748b", "Ajuste retrospectivo"),
    )):
        values = [values_by_lead[str(lead)] for lead in leads]
        bars = right.bar(leads + shift, values, width=.22, color=color, label=label)
        right.bar_label(bars)
    right.set(xticks=leads, xlabel="Cuadros de aviso antes de la pérdida (40 ms cada uno)",
              ylabel="Pérdidas adicionales avisadas", title="Avisos útiles cuadro por cuadro")
    right.set_ylim(bottom=0, top=max(1, right.get_ylim()[1]))
    right.set_yticks(np.arange(int(right.get_ylim()[1]) + 1))
    right.legend(fontsize=8, loc="upper right")
    figure.savefig(output / "fused-late-coverage-by-frame.png", dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    parser.add_argument("--development", type=Path, default=Path("runs/gradual-feasibility-data-v1"))
    parser.add_argument("--data", type=Path, default=Path("runs/fused-coverage-data-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/fused-coverage-v1"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    groups = sensor_channels(ENV_ID)
    frozen_path = args.output / "thresholds-before-test.json"
    if args.phase == "calibrate":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "protocol.json", {
            "training_seeds": [list(seeds) for seeds in DEV], "calibration_seeds": list(CAL), "test_seeds": list(TEST),
            "profiles": PROFILES, "window": COMMON_WINDOW, "feature_history": HISTORY, "models": MODELS,
            "reactive_threshold": FIXED_THRESHOLD, "score_fit": {"seed": RNG_SEED, "epochs": 12, "minibatch": 512},
            "decision": "Earlier of fixed Δv and the fitted causal score; score thresholds from calibration only",
            "primary": "Fused coverage among all eligible late losses in ramp20 under both observed Δv budgets",
            "advancement": {"coverage": MIN_COVERAGE, "seeds": MIN_SEEDS, "retention": MIN_RETENTION,
                            "require_paired_net_gain_lower_95_above_zero": True},
        })
        development = [open_data(args.development / split / "nominal.npz", seeds, groups)
                       for split, seeds in zip(("calibration", "test"), DEV)]
        calibration = open_data(args.data / "calibration/nominal.npz", CAL, groups)
        results = {}
        for model in MODELS:
            state = fit(development, model)
            torch.save(state, args.output / f"{model}.pt")
            score = predict(calibration, model, state)
            record = select_threshold(calibration, score)
            record["calibration"] = evaluate(calibration, alarm_at(calibration, score, record["threshold"]))[0]
            results[model] = {**record, **{k: state[k] for k in ("training_frames", "positive_frames")}}
        write_json(frozen_path, results)
        print(f"Frozen thresholds: { {m: results[m]['threshold'] for m in MODELS} }", flush=True)
        return
    frozen = json.loads(frozen_path.read_text())
    data = open_data(args.data / "test/nominal.npz", TEST, groups)
    reports, export_data = {}, {}
    for model in MODELS:
        state = torch.load(args.output / f"{model}.pt", map_location="cpu", weights_only=True)
        score = predict(data, model, state)
        predictor = alarm_at(data, score, frozen[model]["threshold"])
        report, combined = evaluate(data, predictor)
        hindsight = select_threshold(data, score)
        hindsight_report, hindsight_joint = evaluate(data, alarm_at(data, score, hindsight["threshold"]))
        sensitivity_wins = decisions(data, hindsight_joint)["extra_coverage"]
        report["retrospective_same_budget"] = {
            "note": "Optimized on test outcomes; descriptive, does not alter the frozen model.",
            **{k: hindsight_report[k] for k in ("new_late_coverage", "decision_changed", "budgets", "by_profile",
                                                 "useful_gains", "useful_losses", "late_coverage_by_lead")},
            "examples": [{"seed": int(data["seed"][i]), "friction": float(data["friction"][i]),
                          "profile": str(data["scenario"][i]), "pulse": int(data["pulse_start"][i]),
                          "physical_loss": int(data["target"][i]), "reactive_alarm": int(data["base"][i]),
                          "joint_alarm": int(hindsight_joint[i])} for i in np.flatnonzero(sensitivity_wins)],
        }
        without_retention = select_threshold(data, score, min_retention=0)["threshold"]
        relaxed, _ = evaluate(data, alarm_at(data, score, without_retention))
        report["retrospective_without_retention_guard"] = {
            k: relaxed[k] for k in ("new_late_coverage", "baseline_hits_retained", "budgets", "by_profile")
        }
        reports[model] = report
        export_data[model] = (predictor, combined, score)
    fused = decisions(data, export_data["fused"][1])["extra_coverage"]
    kinematic = decisions(data, export_data["kinematic"][1])["extra_coverage"]
    difference = fused.astype(int) - kinematic
    export(args.output, data, export_data)
    plot(args.output, reports)
    write_json(args.output / "summary.json", {"models": reports,
               "fused_minus_kinematic_late_coverage_per_episode": {
                   "difference": float(difference.mean()), "ci_95": interval(data, difference)}})
    print(f"Fused advancement: {reports['fused']['advance_to_control']}", flush=True)


if __name__ == "__main__":
    main()
