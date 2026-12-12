"""Measure warning time after a pulse becomes visible in the tactile trace."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from train_offline import HORIZON, alarm_metrics, episode_trace, make_windows


TACTILE_DELTA_N = 0.01
SENSITIVITY_N = (0.005, TACTILE_DELTA_N, 0.02)


def paired_divergence(data, episodes, threshold):
    controls = {(ep["seed"], ep["task"]): ep for ep in episodes if ep["condition"] == "control"}
    first_affected = {}
    for ep in episodes:
        if ep["condition"] != "pulse":
            continue
        pulse, control = (
            episode_trace(data, trace, "tactile")
            for trace in (ep, controls[(ep["seed"], ep["task"])])
        )
        common_length = min(len(pulse), len(control))
        delta = np.abs(pulse[:common_length] - control[:common_length]).max(axis=1)
        start = ep["pair_start_frame"]
        np.testing.assert_allclose(delta[:start + 1], 0, atol=1e-10, rtol=0)
        distinctive = np.flatnonzero(delta[start + 1:] >= threshold)
        first_affected[ep["id"]] = int(distinctive[0] + start + 1) if distinctive.size else None
    return first_affected


def event_opportunities(windows, episodes, first_affected):
    by_id = {episode["id"]: episode for episode in episodes}
    rows = []
    for episode_id, onset in sorted(windows.eligible_events):
        ep = by_id[episode_id]
        if ep["condition"] != "pulse" or onset <= ep["pair_start_frame"]:
            continue
        affected = first_affected[episode_id]
        usable = windows.frame[(windows.episode == episode_id) & (windows.frame >= onset - HORIZON)
                               & (windows.frame < onset)]
        observable = usable[usable >= affected] if affected is not None else usable[:0]
        if affected is None or affected >= onset:
            status = "no_tactile_divergence_before_loss"
        elif not observable.size:
            status = "no_eligible_frame_after_divergence"
        else:
            status = "post_divergence_warning_possible"
        rows.append({
            "episode": episode_id, "seed": ep["seed"], "task": ep["task"], "pulse_x_n": ep["pulse_x_n"],
            "pulse_action_frame": ep["pair_start_frame"], "first_affected_frame": affected,
            "loss_frame": onset, "status": status,
            "first_eligible_affected_frame": int(observable[0]) if observable.size else None,
            "max_post_effect_lead_frames": int(onset - observable[0]) if observable.size else 0,
        })
    return rows


def counts_by_status(rows, step_ms):
    leads = [row["max_post_effect_lead_frames"] * step_ms for row in rows if row["max_post_effect_lead_frames"]]
    return {
        "eligible_losses_after_pulse_start": len(rows),
        "losses_with_eligible_affected_frame": len(leads),
        "losses_without_tactile_divergence_before_onset": sum(
            row["status"] == "no_tactile_divergence_before_loss" for row in rows
        ),
        "losses_without_eligible_frame_after_divergence": sum(
            row["status"] == "no_eligible_frame_after_divergence" for row in rows
        ),
        "possible_lead_at_least_80ms": sum(lead >= 80 - 1e-6 for lead in leads),
        "median_max_possible_lead_ms": float(np.median(leads)) if leads else None,
    }


def plot_leads(path, rows, models, step_ms):
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    frames = np.array([row["max_post_effect_lead_frames"] for row in rows])
    bins = np.arange(HORIZON + 1)
    ax.bar(bins, np.bincount(frames, minlength=len(bins)), color="#b9d5d9", label="Máximo por evento")
    for name, label, color in (("persistencia", "Persistencia", "#0f766e"), ("mlp_1", "MLP, 1 fotograma", "#7d3582"),
                               ("mlp_8", "MLP, 8 fotogramas", "#b43d26")):
        frequency = [models[name]["post_effect_leads_frames"].count(int(frame)) for frame in bins[1:]]
        ax.plot(bins[1:], frequency, marker="o", label=label, color=color)
    ax.set(title="Tiempo para avisar tras el primer cambio táctil", xlabel="Adelanto máximo o efectivo (ms)",
           ylabel="Pérdidas de apoyo", xticks=bins, xticklabels=[str(round(i * step_ms)) for i in bins])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/offline-data-v1"))
    parser.add_argument("--offline", type=Path, default=Path("runs/offline-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/reaction-window-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    offline = json.loads((args.offline / "metrics.json").read_text(encoding="utf-8"))
    episodes = [ep for ep in manifest["episodes"] if ep["split"] == "test"]
    with np.load(args.data / "trajectories.npz") as archive:
        data = dict(archive)
    windows = make_windows(data, episodes, manifest["sensor_groups"], manifest["support_rule"])
    scores = np.genfromtxt(args.offline / "test-scores.csv", delimiter=",", names=True)
    for column, target in (("episode", windows.episode), ("frame", windows.frame), ("loss_next_five", windows.label)):
        np.testing.assert_array_equal(scores[column], target)
    step_s = offline["step_s"]
    step_ms = 1000 * step_s

    sensitivity = {}
    for threshold in SENSITIVITY_N:
        affected = paired_divergence(data, episodes, threshold)
        cases = event_opportunities(windows, episodes, affected)
        sensitivity[str(threshold)] = counts_by_status(cases, step_ms)
        if threshold == TACTILE_DELTA_N:
            rows = cases

    models = {}
    for metric in offline["results"]:
        name, threshold = metric["model"], metric["threshold"]
        metrics, hits, _ = alarm_metrics(windows, scores[name], threshold if threshold is not None else np.inf, step_s)
        if metrics != metric["test"]:
            raise RuntimeError(f"Saved scores did not reproduce the original test alarms for {name}")
        pre, post = [], []
        for row in rows:
            affected_frame = row["first_affected_frame"]
            onset = row["loss_frame"]
            alarm = hits.get((row["episode"], onset))
            row[f"{name}_alarm_frame"] = alarm
            if alarm is not None:
                leads = post if affected_frame is not None and alarm >= affected_frame else pre
                leads.append(onset - alarm)
        models[name] = {
            "hits_before_observed_divergence": len(pre),
            "hits_after_observed_divergence": len(post),
            "post_effect_leads_frames": post,
            "median_post_effect_lead_ms": float(np.median(post) * step_ms) if post else None,
        }

    report = {
        "delta_n": TACTILE_DELTA_N, "control_step_ms": step_ms, "all_test_eligible_losses": len(windows.eligible_events),
        "sensitivity": sensitivity, "frozen_models": models,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "events.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_leads(args.output / "lead-time.png", rows, models, step_ms)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
