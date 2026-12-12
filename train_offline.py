"""Train and evaluate tactile forecasts of support loss in saved episodes."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch import nn

from record_rollout import CONTACT_GROUPS
from run_reactive import ThumbCorrection


HISTORY = 8
HORIZON = 5
FALSE_ALARM_BUDGET = 12.0
MODEL_SEED = 101
EPOCHS = 24


@dataclass
class Windows:
    tactile: np.ndarray
    episode: np.ndarray
    frame: np.ndarray
    label: np.ndarray
    events: dict
    eligible_events: set
    thumb: np.ndarray


def episode_trace(data, episode, field):
    start = episode["offset"]
    return data[field][start:start + episode["length"]]


def make_windows(data, episodes, groups, rule):
    inputs, ids, frames, labels, thumb_scores = [], [], [], [], []
    events, eligible_events = {}, set()
    stable_samples, loss_samples = rule["stable_samples"], rule["loss_samples"]
    for episode in episodes:
        episode_id = episode["id"]
        tactile = episode_trace(data, episode, "tactile")
        support = episode_trace(data, episode, "supporting_fingers")
        onsets = episode_trace(data, episode, "loss_onset")
        events[episode_id] = np.flatnonzero(onsets)
        thumb = ThumbCorrection(groups["th"], actuator=0)
        alerts = [bool(thumb(sample, np.zeros(1))[0]) for sample in tactile]
        thumb_onset = np.flatnonzero(alerts)[:1]
        start = max(HISTORY, stable_samples) - 1
        end = len(tactile) - HORIZON - loss_samples + 1
        for frame in range(start, end):
            if np.any(support[frame - stable_samples + 1:frame + 1] < rule["min_fingers"]):
                continue
            future = events[episode_id]
            future = future[(future > frame) & (future <= frame + HORIZON)]
            inputs.append(tactile[frame - HISTORY + 1:frame + 1])
            ids.append(episode_id)
            frames.append(frame)
            labels.append(bool(future.size))
            thumb_scores.append(frame in thumb_onset)
            eligible_events.update((episode_id, int(onset)) for onset in future)
    return Windows(np.stack(inputs), np.array(ids), np.array(frames), np.array(labels),
                   events, eligible_events, np.array(thumb_scores, dtype=float))


def average_precision(labels, scores):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(order) - 1]
    positives = np.cumsum(labels[order])[group_ends]
    precision = positives / (group_ends + 1)
    return float(np.sum(precision * np.diff(np.r_[0, positives])) / positives[-1])


def baselines(windows, groups, rule):
    finger_peaks = np.stack([windows.tactile[:, :, groups[key]].max(axis=2)
                             for key in CONTACT_GROUPS if key != "pa"], axis=2)
    current = finger_peaks[:, -1, :]
    index = -rule["min_fingers"]
    threshold = rule["threshold_n"]
    persistence = threshold - np.partition(current, index, axis=1)[:, index]
    slope = (current - finger_peaks[:, -3, :]) / 2
    projected_steps = np.arange(1, HORIZON + rule["loss_samples"])
    projection = np.maximum(0, current[:, None, :] + slope[:, None, :] * projected_steps[None, :, None])
    deficits = threshold - np.partition(projection, index, axis=2)[:, :, index]
    sustained = np.lib.stride_tricks.sliding_window_view(deficits, rule["loss_samples"], axis=1).min(axis=2)
    return {"persistencia": persistence, "tendencia": sustained.max(axis=1), "pulgar": windows.thumb}


def fit(train, validation, history):
    torch.manual_seed(MODEL_SEED)
    channels = torch.as_tensor(np.log1p(train.tactile[:, -history:, :]), dtype=torch.float32)
    center = channels.mean(dim=(0, 1))
    scale = channels.std(dim=(0, 1)).clamp_min(0.02)
    x = ((channels - center) / scale).flatten(1)
    labels = torch.as_tensor(train.label, dtype=torch.float32)
    n_positive = float(labels.sum())
    model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Linear(48, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(labels) - n_positive) / n_positive))
    best_ap = -1.0
    best = None
    for epoch in range(1, EPOCHS + 1):
        for batch in torch.randperm(len(labels)).split(256):
            loss = loss_fn(model(x[batch]).squeeze(1), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        ap = average_precision(validation.label, predict(model, validation, history, center, scale))
        if ap > best_ap:
            best_ap, best = ap, {"epoch": epoch, "state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state_dict"])
    return model, {**best, "center": center, "scale": scale, "history": history, "horizon": HORIZON}


@torch.no_grad()
def predict(model, windows, history, center, scale):
    x = torch.as_tensor(np.log1p(windows.tactile[:, -history:, :]), dtype=torch.float32)
    return model(((x - center) / scale).flatten(1)).squeeze(1).sigmoid().numpy()


def alarm_metrics(windows, scores, threshold, step_s):
    previous_episode, last_alarm = -1, -HORIZON
    hits, alarms = {}, []
    for index in np.flatnonzero(scores >= threshold):
        episode, frame = int(windows.episode[index]), int(windows.frame[index])
        if episode != previous_episode:
            previous_episode, last_alarm = episode, -HORIZON
        if frame - last_alarm < HORIZON:
            continue
        last_alarm = frame
        alarms.append((episode, frame))
        for onset in windows.events[episode]:
            key = (episode, int(onset))
            if frame < onset <= frame + HORIZON and key not in hits:
                hits[key] = frame
                break
    false_alarms = len(alarms) - len(hits)
    leads = [(onset - hits[(episode, onset)]) * step_s * 1000 for episode, onset in hits]
    return {
        "hits": len(hits), "events": len(windows.eligible_events), "false_alarms": false_alarms,
        "false_alarms_per_min": false_alarms * 60 / (len(windows.label) * step_s),
        "median_lead_ms": float(np.median(leads)) if leads else None,
    }, hits, alarms


def choose_threshold(windows, scores, step_s):
    candidates = np.unique(np.r_[np.quantile(scores, np.linspace(0, 1, 161)), np.inf])
    best = (-1, 0, 0)
    chosen = np.inf
    for threshold in candidates:
        metrics, _, _ = alarm_metrics(windows, scores, threshold, step_s)
        if metrics["false_alarms_per_min"] <= FALSE_ALARM_BUDGET:
            key = (metrics["hits"], -metrics["false_alarms"], metrics["median_lead_ms"] or 0)
            if key > best:
                best, chosen = key, threshold
    return float(chosen)


def plot_error(output, data, episode, windows, scores, threshold, hits, alarms, groups):
    missed = sorted(windows.eligible_events - hits.keys())
    if not missed:
        return None
    episode_id, onset = next((error for error in missed if error[0] == episode["id"]), missed[0])
    assert episode_id == episode["id"]
    tactile = episode_trace(data, episode, "tactile")
    counts = episode_trace(data, episode, "supporting_fingers")
    frame = np.arange(len(counts))
    same_episode = windows.episode == episode_id
    fig = Figure(figsize=(9, 6), layout="constrained")
    fig.suptitle(f"Pérdida sin aviso del MLP · episodio de prueba {episode_id} · semilla {episode['seed']}")
    tactile_ax, score_ax, support_ax = fig.subplots(3, 1, sharex=True)
    for group, name in CONTACT_GROUPS.items():
        if group != "pa":
            tactile_ax.plot(frame, tactile[:, groups[group]].max(axis=1), label=name)
    tactile_ax.legend(ncol=5, fontsize=8)
    tactile_ax.set_ylabel("Pico táctil (N)")
    score_ax.scatter(windows.frame[same_episode], scores[same_episode], s=12, color="#0f766e")
    if np.isfinite(threshold):
        score_ax.axhline(threshold, ls=":", color="0.4", label="Umbral de alarma")
        score_ax.legend(fontsize=8, loc="upper right")
    score_ax.set_ylabel("Puntuación del MLP")
    support_ax.step(frame, counts, where="mid", color="#1e3a8a")
    support_ax.set_ylabel("Dedos en apoyo")
    support_ax.set_xlabel("Fotograma")
    support_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    for axis in (tactile_ax, score_ax, support_ax):
        axis.axvspan(onset - HORIZON - .5, onset - .5, color="#edacf0", alpha=0.25)
        axis.axvline(onset, color="#b91c1c", ls="--", lw=1.1)
        axis.grid(alpha=0.18)
    support_ax.set_xlim(max(0, onset - 14), min(len(counts) - 1, onset + 14))
    fig.savefig(output / "missed-event.png", dpi=150)
    return {"episode": episode, "onset_frame": onset,
            "alarm_frames": [frame for identifier, frame in alarms if identifier == episode_id]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/offline-data-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/offline-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    torch.set_num_threads(1)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    splits = ("train", "validation", "test")
    episodes = {split: [ep for ep in manifest["episodes"] if ep["split"] == split] for split in splits}
    seed_sets = [set(manifest["split_seeds"][split]) for split in splits]
    if sum(map(len, seed_sets)) != len(set.union(*seed_sets)):
        raise ValueError("An initial-state seed appears in more than one split")
    groups, rule = manifest["sensor_groups"], manifest["support_rule"]
    with np.load(args.data / "trajectories.npz") as archive:
        data = dict(archive)
    windows = {split: make_windows(data, episodes[split], groups, rule) for split in splits}
    if any(not (0 < batch.label.sum() < len(batch.label)) for batch in windows.values()):
        raise ValueError("Each split must contain both positive and negative windows")
    step_s = float(data["time_s"][1] - data["time_s"][0])
    validation, test = windows["validation"], windows["test"]
    val_scores, test_scores = baselines(validation, groups, rule), baselines(test, groups, rule)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, history in (("mlp_1", 1), ("mlp_8", HISTORY)):
        model, state = fit(windows["train"], validation, history)
        for batch, target in ((validation, val_scores), (test, test_scores)):
            target[name] = predict(model, batch, history, state["center"], state["scale"])
        torch.save(state, args.output / f"{name}.pt")

    results = []
    for name, scores in test_scores.items():
        threshold = choose_threshold(validation, val_scores[name], step_s)
        val_metrics, _, _ = alarm_metrics(validation, val_scores[name], threshold, step_s)
        metrics, hits, alarms = alarm_metrics(test, scores, threshold, step_s)
        results.append({"model": name, "threshold": threshold if np.isfinite(threshold) else None,
                        "test_ap": average_precision(test.label, scores), "test": metrics, "validation": val_metrics})
        if name == "mlp_8" and test.eligible_events - hits.keys():
            episode_id, _ = min(test.eligible_events - hits.keys())
            episode = next(ep for ep in episodes["test"] if ep["id"] == episode_id)
            error = plot_error(args.output, data, episode, test, scores, threshold, hits, alarms, groups)
            (args.output / "missed-event.json").write_text(json.dumps(error, indent=2) + "\n", encoding="utf-8")

    accounting = {
        split: {"episodes": len(episodes[split]), "seeds": len({ep["seed"] for ep in episodes[split]}),
                "windows": len(batch.label), "positive_windows": int(batch.label.sum()),
                "all_labeled_events": sum(map(len, batch.events.values())), "eligible_events": len(batch.eligible_events)}
        for split, batch in windows.items()
    }
    report = {"history_frames": HISTORY, "horizon_frames": HORIZON, "step_s": step_s,
              "validation_false_alarms_budget_per_evaluated_minute": FALSE_ALARM_BUDGET,
              "splits": accounting, "results": results}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "test-scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "frame", "loss_next_five", *test_scores])
        writer.writerows(zip(test.episode, test.frame, test.label.astype(int), *test_scores.values()))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
