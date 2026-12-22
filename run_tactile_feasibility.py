"""Calibrate and independently test a causal tactile alert on nominal rollouts."""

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
from record_rollout import (
    ENV_ID, LOSS_SAMPLES, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES, SUPPORT_THRESHOLD_N,
    TOUCH_CHANNELS,
)
from run_alarm_intervention import FIXED_THRESHOLD
from run_closed_loop import RECOVERY_SPEED_M_S
from tune_turning_a import write_json


TRAIN, CALIBRATION, TEST = range(6600, 6856), range(6856, 6984), range(7400, 7784)
BOOTS, RNG_SEED = 5000, 41291
HISTORY, HORIZON, STEPS = 4, 5, 85
FRAME = np.arange(STEPS)[None, :]
LAST_FRAME = STEPS - HORIZON - (LOSS_SAMPLES - 1)
FRICTIONS = (0.65, 1.0, 1.35)
PROFILES = ("control", "abrupt", "ramp")
RATE_TARGET, SEED_TARGET = .20, 6
CONTROL_METRICS = ("false_1_5", "control_alarm")


def load_development(source):
    with (source / "pairs.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    data = {}
    fields = {
        "physical_count": "supporting_fingers", "loss_onset": "support_loss_onset",
        "relative_speed": "cube_relative_speed_m_s", "velocity_change": "velocity_change_m_s",
        "reactive_alarm": "alarm", "archived_gate": "eligible_gate",
    }
    for row in rows:
        seed, friction, profile = int(row["seed"]), float(row["friction"]), row["condition"]
        with np.load(source / row["trace_continue"]) as trace:
            np.testing.assert_array_equal(trace["executed_action"], trace["nominal_action"])
            sample = {name: trace[key] for name, key in fields.items()}
            sample.update(seed=seed, friction=friction, scenario=profile, pulse_start=int(row["pulse_start_action"]),
                          tactile=trace["observation"][:, -TOUCH_CHANNELS:])
        for key, value in sample.items():
            data.setdefault(key, []).append(value)
    return {key: np.asarray(values) for key, values in data.items()}


def prepare(data, seeds, groups, *, profiles=PROFILES, target_window=12):
    keys = list(zip(data["seed"], data["friction"], data["scenario"]))
    expected = {(seed, mu, case) for seed in seeds for mu in FRICTIONS for case in profiles}
    assert set(keys) == expected and len(keys) == len(expected)
    peaks = np.stack([data["tactile"][:, :STEPS, channels].max(axis=2) for channels in groups], axis=2)
    count = (peaks >= SUPPORT_THRESHOLD_N).sum(axis=2)
    if "tactile_count" in data:
        np.testing.assert_array_equal(count, data["tactile_count"])
    settled = (count >= MIN_SUPPORTING_FINGERS) & (data["relative_speed"][:, :STEPS] <= RECOVERY_SPEED_M_S)
    armed = np.maximum.accumulate(np.sum(np.stack(
        [np.pad(settled[:, :STEPS - i], ((0, 0), (i, 0))) for i in range(STABLE_SAMPLES)]
    ), axis=0) == STABLE_SAMPLES, axis=1)
    gate = armed & (FRAME >= PULSE_START_STEP + STABLE_SAMPLES)
    raw_crossings = gate & (data["velocity_change"][:, :STEPS] >= FIXED_THRESHOLD)
    np.testing.assert_array_equal(first_crossing(raw_crossings), first_crossing(data["reactive_alarm"]))
    assert np.all(data["reactive_alarm"].sum(axis=1) <= 1)
    np.testing.assert_array_equal(data["archived_gate"],
                                  gate & ((np.cumsum(data["reactive_alarm"], axis=1) - data["reactive_alarm"]) == 0))
    eligible = gate & (FRAME <= LAST_FRAME)
    raw_loss = data["loss_onset"]
    offsets = np.arange(STEPS + 1)[None, :] - data["pulse_start"][:, None]
    target_mask = raw_loss & (offsets > 0) & (offsets <= target_window) & (data["scenario"] != "control")[:, None]
    target = first_crossing(target_mask)
    remaining = target[:, None] - FRAME
    target_eligible = (eligible & (remaining >= 1) & (remaining <= HORIZON)).any(axis=1)
    horizons = np.stack([np.pad(raw_loss[:, i:i + STEPS], ((0, 0), (0, i - 1)))
                         for i in range(1, HORIZON + 1)])
    history = np.pad(np.log1p(peaks), ((0, 0), (HISTORY - 1, 0), (0, 0)), mode="edge")
    history = np.stack([history[:, i:i + STEPS] for i in range(HISTORY)], axis=2)
    return {**data, "features": history.reshape(len(keys), STEPS, -1).astype(np.float32), "eligible": eligible,
            "base": first_crossing(raw_crossings & eligible), "target": target, "target_eligible": target_eligible,
            "loss_within_1_5": horizons.any(axis=0), "loss_within_2_5": horizons[1:].any(axis=0)}


def first_crossing(crossings):
    return np.where(crossings.any(axis=1), crossings.argmax(axis=1), -1)


def decisions(data, alarm):
    exists = alarm >= 0
    lead = data["target"] - alarm
    target = data["target_eligible"]
    after_pulse = alarm > data["pulse_start"]
    useful = exists & target & after_pulse & (lead >= 2) & (lead <= HORIZON)
    base_before_loss = (data["base"] >= 0) & (data["base"] < data["target"])
    return {
        "alarm": exists,
        "false_1_5": exists & ~data["loss_within_1_5"][np.arange(len(alarm)), alarm],
        "control_alarm": exists & (data["scenario"] == "control"),
        "post_pulse_hit_2_5": useful,
        "strict_win": useful & base_before_loss & (alarm < data["base"]),
        "extra_coverage": useful & ~base_before_loss,
        "before_or_at_pulse": exists & ~after_pulse & (data["scenario"] != "control"),
    }


def opportunities(data):
    remaining = data["target"][:, None] - FRAME
    timing = data["eligible"] & (FRAME > data["pulse_start"][:, None]) & (remaining >= 2) & (remaining <= HORIZON)
    before_loss = (data["base"] >= 0) & (data["base"] < data["target"])
    strict = before_loss & (timing & (FRAME < data["base"][:, None])).any(axis=1)
    return {"post_pulse_2_5": timing.any(axis=1), "strict_window": strict,
            "extra_coverage_window": timing.any(axis=1) & ~before_loss}


def scores(model, data, center, scale):
    with torch.inference_mode():
        return torch.sigmoid(model((torch.from_numpy(data["features"]) - center) / scale)).squeeze(-1).numpy()


def new_model():
    return nn.Sequential(nn.Linear(HISTORY * 5, 24), nn.ReLU(), nn.Linear(24, 1))


def fit(data):
    torch.manual_seed(RNG_SEED)
    torch.set_num_threads(2)
    inputs = torch.from_numpy(data["features"][data["eligible"]])
    target = torch.from_numpy(data["loss_within_2_5"][data["eligible"]].astype(np.float32))
    center, scale = inputs.mean(dim=0), inputs.std(dim=0).clamp(min=.01)
    inputs = (inputs - center) / scale
    model = new_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - target.mean()) / target.mean())
    for _ in range(12):
        for indices in torch.randperm(len(inputs)).split(512):
            optimizer.zero_grad()
            loss_fn(model(inputs[indices]).squeeze(-1), target[indices]).backward()
            optimizer.step()
    return model.eval(), center, scale


def tactile_alarm(data, score, threshold):
    if threshold is None:
        return np.full(len(score), -1, dtype=int)
    return first_crossing(data["eligible"] & (score >= threshold))


def calibrate(data, score):
    base = decisions(data, data["base"])
    budget = {metric: int(base[metric].sum()) for metric in CONTROL_METRICS}
    eligible_scores = np.where(data["eligible"], score, -np.inf)
    running_max = np.maximum.accumulate(eligible_scores, axis=1)
    records = eligible_scores > np.c_[np.full(len(score), -np.inf), running_max[:, :-1]]
    thresholds = np.unique(eligible_scores[records])
    best_threshold = None
    best = (0, 0, 0, float("inf"))
    feasible = 1
    for threshold in thresholds:
        decision = decisions(data, first_crossing(eligible_scores >= threshold))
        if any(decision[key].sum() > budget[key] for key in CONTROL_METRICS):
            continue
        feasible += 1
        rank = (int(decision["strict_win"].sum()), int(decision["post_pulse_hit_2_5"].sum()),
                -int(decision["false_1_5"].sum()), float(threshold))
        if rank > best:
            best, best_threshold = rank, float(threshold)
    return {"threshold": best_threshold, "budget": budget, "thresholds_examined": len(thresholds) + 1,
            "feasible_thresholds": feasible}


def bootstrap_rate(data, flags):
    _, clusters = np.unique(data["seed"], return_inverse=True)
    n = len(np.unique(clusters))
    draw = np.random.default_rng(RNG_SEED).integers(0, n, size=(BOOTS, n))
    numer = np.bincount(clusters, weights=flags, minlength=n)[draw].sum(axis=1)
    denom = np.bincount(clusters, weights=data["target_eligible"], minlength=n)[draw].sum(axis=1)
    valid = denom > 0
    return np.quantile(numer[valid] / denom[valid], [.025, .975]).tolist()


def summarize(data, tactile, *, profiles=PROFILES):
    base = decisions(data, data["base"])
    candidate = decisions(data, tactile)
    ceilings = opportunities(data)

    def counts(mask):
        n = int((mask & data["target_eligible"]).sum())
        wins = mask & candidate["strict_win"]
        return {
            "episodes": int(mask.sum()), "eligible_losses": n,
            "reactive": {k: int((mask & v).sum()) for k, v in base.items()},
            "tactile": {k: int((mask & v).sum()) for k, v in candidate.items()},
            "opportunities": {k: int((mask & v).sum()) for k, v in ceilings.items()},
            "advance_rate": int(wins.sum()) / n if n else None,
            "advance_seeds": len(np.unique(data["seed"][wins])),
        }

    total = counts(np.ones(len(tactile), bool))
    total["advance_ci_95"] = bootstrap_rate(data, candidate["strict_win"])
    total["strict_window_ci_95"] = bootstrap_rate(data, ceilings["strict_window"])
    total["budget_passed"] = all(total["tactile"][metric] <= total["reactive"][metric] for metric in CONTROL_METRICS)
    total["advance_to_control"] = (total["budget_passed"] and total["advance_rate"] >= RATE_TARGET
                                   and total["advance_seeds"] >= SEED_TARGET)
    total["by_profile"] = {case: counts(data["scenario"] == case) for case in profiles}
    total["by_friction"] = {str(mu): counts(data["friction"] == mu) for mu in FRICTIONS}
    winners = candidate["strict_win"]
    total["winning_advance_frames"] = {str(int(v)): int(n) for v, n in zip(
        *np.unique((data["base"] - tactile)[winners], return_counts=True))}
    total["winning_lead_frames"] = {str(int(v)): int(n) for v, n in zip(
        *np.unique((data["target"] - tactile)[winners], return_counts=True))}
    return total


def export_frames(output, data, tactile, score):
    candidate = decisions(data, tactile)
    base = decisions(data, data["base"])
    ceiling = opportunities(data)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as episodes, gzip.open(
        output / "frames.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=3
    ) as traces:
        writer = csv.writer(episodes)
        frame_writer = csv.writer(traces)
        writer.writerow(["seed", "friction", "profile", "pulse", "loss", "eligible_loss", "reactive", "tactile",
                         "advance_frames", "tactile_lead_frames", "strict_win", "possible", "extra_coverage",
                         "reactive_false_1_5", "tactile_false_1_5"])
        frame_writer.writerow(["seed", "friction", "profile", "pulse", "loss", "frame", "offset_from_pulse",
                               "physical_fingers", "loss_onset", "eligible", "velocity_change_m_s", "tactile_score",
                               "reactive_alarm", "tactile_alarm", "loss_within_1_5"])
        for i, index in enumerate(zip(data["seed"], data["friction"], data["scenario"], data["pulse_start"],
                                      data["target"])):
            reactive, tactile_frame = data["base"][i], tactile[i]
            offset = int(reactive - tactile_frame) if min(reactive, tactile_frame) >= 0 else None
            lead = int(data["target"][i] - tactile_frame) if min(data["target"][i], tactile_frame) >= 0 else None
            writer.writerow([*index, data["target_eligible"][i], reactive, tactile_frame, offset, lead,
                             candidate["strict_win"][i], ceiling["strict_window"][i], candidate["extra_coverage"][i],
                             base["false_1_5"][i], candidate["false_1_5"][i]])
            for frame in range(STEPS + 1):
                active = frame < STEPS
                frame_writer.writerow([
                    *index, frame, frame - index[3], data["physical_count"][i, frame], data["loss_onset"][i, frame],
                    active and data["eligible"][i, frame], data["velocity_change"][i, frame] if active else None,
                    score[i, frame] if active else None, reactive == frame, tactile_frame == frame,
                    data["loss_within_1_5"][i, frame] if active else None,
                ])


def plot(output, data, tactile, report):
    fig = Figure(figsize=(10.5, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    leads = np.arange(2, 6)
    for offset, (alarm, label, color) in zip(
        (-.18, .18), ((data["base"], "Δv actual", "#2563eb"), (tactile, "MLP táctil", "#0f766e"))
    ):
        events = decisions(data, alarm)["post_pulse_hit_2_5"]
        counts = [int((events & (data["target"] - alarm == lead)).sum()) for lead in leads]
        bars = left.bar(leads + offset, counts, width=.33, label=label, color=color)
        left.bar_label(bars)
    left.set(xticks=leads, xlabel="Cuadros de aviso antes de la pérdida", ylabel="Pérdidas avisadas después del pulso")
    left.margins(y=.16)
    left.legend()
    subsets = [report, report["by_profile"]["abrupt"], report["by_profile"]["ramp"]]
    x = np.arange(len(subsets))
    for offset, key, label, color in zip((-.18, .18), ("opportunities", "tactile"),
                                         ("Máximo temporal", "MLP táctil"), ("#64748b", "#0f766e")):
        metric = "strict_window" if key == "opportunities" else "strict_win"
        bars = right.bar(x + offset, [100 * cell[key][metric] / cell["eligible_losses"] for cell in subsets],
                         label=label, color=color, width=.33)
        right.bar_label(bars, fmt="%.1f %%")
    right.axhline(20, color="0.5", linestyle=":", label="Criterio del 20 %")
    right.set(xticks=x, xticklabels=["Total", "Brusco", "Rampa"], ylim=(0, 24),
              ylabel="Pérdidas elegibles con aviso antes de Δv (%)")
    right.legend(fontsize=8, loc="upper right")
    fig.savefig(output / "tactile-lead-by-frame.png", dpi=165)


def plot_example(output, data, tactile, score, threshold):
    examples = np.flatnonzero(decisions(data, tactile)["strict_win"])
    if not examples.size:
        return None
    i = int(examples[0])
    pulse, loss, reactivity, alert = (int(value[i]) for value in (data["pulse_start"], data["target"],
                                                                data["base"], tactile))
    frames = np.arange(max(0, pulse - 3), min(STEPS, loss + 4))
    fig = Figure(figsize=(8, 5), layout="constrained")
    tactile_ax, reactive_ax = fig.subplots(2, 1, sharex=True)
    tactile_ax.plot(frames, score[i, frames], "o-", color="#0f766e", label="MLP táctil")
    tactile_ax.axhline(threshold, color="#0f766e", linestyle="--", label="Umbral congelado")
    reactive_ax.plot(frames, data["velocity_change"][i, frames], "o-", color="#2563eb", label="Δv actual")
    reactive_ax.axhline(FIXED_THRESHOLD, color="#2563eb", linestyle="--", label="Umbral de Δv")
    for ax in (tactile_ax, reactive_ax):
        ax.axvline(pulse, color="0.5", linestyle=":", label="Inicio del pulso")
        ax.axvline(loss, color="#a14b1d", linestyle=":", label="Inicio de pérdida física")
        ax.grid(axis="y", alpha=.2)
    for ax, frame, signal, color in ((tactile_ax, alert, score, "#0f766e"),
                                     (reactive_ax, reactivity, data["velocity_change"], "#2563eb")):
        ax.scatter(frame, signal[i, frame], color=color, marker="D", s=45, zorder=5, label="Primera alarma")
        ax.legend(fontsize=8, loc="best", ncol=2)
    tactile_ax.set_ylabel("Puntuación del MLP")
    reactive_ax.set_ylabel("Cambio de velocidad (m/s)")
    reactive_ax.set(xlabel="Cuadro de simulación (40 ms por cuadro)", xticks=frames)
    fig.suptitle(f"Un adelanto útil · semilla {data['seed'][i]} · fricción {data['friction'][i]:g}")
    fig.savefig(output / "tactile-lead-example.png", dpi=165)
    return {"seed": int(data["seed"][i]), "friction": float(data["friction"][i]), "profile": str(data["scenario"][i]),
            "pulse": pulse, "loss": loss, "reactive": reactivity, "tactile": alert}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    parser.add_argument("--development", type=Path, default=Path("runs/stable-support-gate-v1"))
    parser.add_argument("--new-data", type=Path, default=Path("runs/tactile-feasibility-data-v1/nominal.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/tactile-feasibility-v1"))
    args = parser.parse_args()
    groups = sensor_channels(ENV_ID)
    if args.phase == "calibrate":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "protocol.json", {
            "training_seeds": list(TRAIN), "calibration_seeds": list(CALIBRATION), "test_seeds": list(TEST),
            "development_source": str(args.development), "test_source": str(args.new_data),
            "history": HISTORY, "maximum_alarm_frame": LAST_FRAME, "reactive_threshold": FIXED_THRESHOLD,
            "horizon_frames": HORIZON, "target_window_after_pulse": 12,
            "advancement": {"minimum_fraction": RATE_TARGET, "minimum_distinct_seeds": SEED_TARGET,
                            "require_budgets_in_test": list(CONTROL_METRICS)},
            "fit": {"epochs": 12, "minibatch": 512, "hidden_units": 24, "optimizer": "AdamW",
                    "learning_rate": .002, "seed": RNG_SEED},
        })
        data = load_development(args.development)
        train_mask = np.isin(data["seed"], TRAIN)
        train = prepare({k: v[train_mask] for k, v in data.items()}, TRAIN, groups)
        calibration = prepare({k: v[~train_mask] for k, v in data.items()}, CALIBRATION, groups)
        model, center, scale = fit(train)
        score = scores(model, calibration, center, scale)
        selected = calibrate(calibration, score)
        torch.save({"model": model.state_dict(), "center": center, "scale": scale}, args.output / "tactile_mlp.pt")
        calibration_metrics = summarize(calibration, tactile_alarm(calibration, score, selected["threshold"]))
        write_json(args.output / "threshold-before-test.json", {**selected, "calibration": calibration_metrics})
        print(f"Frozen tactile threshold: {selected['threshold']} · budgets {selected['budget']}", flush=True)
        return
    with (args.output / "threshold-before-test.json").open() as file:
        threshold = json.load(file)["threshold"]
    state = torch.load(args.output / "tactile_mlp.pt", map_location="cpu", weights_only=True)
    model = new_model()
    model.load_state_dict(state["model"])
    with np.load(args.new_data) as nominal:
        data = prepare(dict(nominal), TEST, groups)
    score = scores(model.eval(), data, state["center"], state["scale"])
    tactile = tactile_alarm(data, score, threshold)
    report = summarize(data, tactile)
    export_frames(args.output, data, tactile, score)
    plot(args.output, data, tactile, report)
    report["example"] = plot_example(args.output, data, tactile, score, threshold)
    envelope_threshold = calibrate(data, score)["threshold"]
    envelope_alarm = decisions(data, tactile_alarm(data, score, envelope_threshold))
    report["retrospective_same_budget_ceiling_for_this_score"] = {
        "interpretation": "Best possible first threshold crossing on these test scores under both observed budgets. "
                          "Retrospective sensitivity only; the frozen threshold stays unchanged.",
        "strict_win": int(envelope_alarm["strict_win"].sum()),
        "post_pulse_hit_2_5": int(envelope_alarm["post_pulse_hit_2_5"].sum()),
        **{metric: int(envelope_alarm[metric].sum()) for metric in CONTROL_METRICS},
    }
    write_json(args.output / "summary.json", report)
    print(f"Test advance: {report['tactile']['strict_win']}/{report['eligible_losses']} · "
          f"advance to control: {report['advance_to_control']}", flush=True)


if __name__ == "__main__":
    main()
