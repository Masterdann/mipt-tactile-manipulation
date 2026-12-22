"""Compare fixed one-shot offline alarm rules on archived nominal rollouts."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn

from collect_offline import sensor_groups
from record_rollout import (
    CONTACT_GROUPS, ENV_ID, LOSS_SAMPLES, REPLAY_ATOL, SUPPORT_THRESHOLD_N,
    TOUCH_CHANNELS, support_events,
)
from tune_turning_a import evaluation_start, write_json

SOURCES = {"development": ("recovery-lead-v1", range(2700, 2764)), "test": ("grip-comparison-v1", range(2900, 2964))}
METHODS = ("velocity_change", "persistence", "mlp_1")
CASES = ("control", "lateral", "upward", "outward")
FRICTIONS = (0.65, 1.0, 1.35)
FINAL_FRAME = 85
HORIZON = 5
TARGET_WINDOW = 12
LAST_ALARM_FRAME = FINAL_FRAME - HORIZON - (LOSS_SAMPLES - 1)
ALARM_FRAMES = np.arange(FINAL_FRAME)
LABEL_FRAMES = np.arange(FINAL_FRAME + 1)
BOOTSTRAP_SEED = 7243
BOOTSTRAP_N = 5000
CHECKPOINT = "offline-v1/mlp_1.pt"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["history"] != 1 or state["horizon"] != HORIZON:
        raise ValueError("Unexpected history or horizon in offline checkpoint")
    model = nn.Sequential(nn.Linear(TOUCH_CHANNELS, 48), nn.ReLU(), nn.Linear(48, 1))
    model.load_state_dict(state["state_dict"])
    return model.eval(), state["center"], state["scale"]


def validate_sources(root):
    metadata = {split: read_json(root / name / "protocol.json") for split, (name, _) in SOURCES.items()}
    for split, (_, seeds) in SOURCES.items():
        settings = metadata[split]
        if (settings["environment"], tuple(settings["coefficients"]), settings["seeds"]) != (ENV_ID, FRICTIONS, list(seeds)):
            raise ValueError(f"Unexpected environment, frictions or seeds in {split}")
    shared = ("pulse_config", "drive", "zone", "pause_min_steps", "ramp_steps", "retain_grip_steps")
    if any(metadata["development"][key] != metadata["test"][key] for key in shared):
        raise ValueError("The archived nominal protocols differ")
    dev_seeds, test_seeds = (set(metadata[split]["seeds"]) for split in SOURCES)
    model_splits = read_json(root / "offline-data-v1/manifest.json")["split_seeds"]
    model_seeds = {seed for seeds in model_splits.values() for seed in seeds}
    if dev_seeds & test_seeds or (dev_seeds | test_seeds) & model_seeds:
        raise ValueError("Seed overlap between archived data splits")
    detector = metadata["test"]["detector"]
    if detector["scorer"] != METHODS[0]:
        raise ValueError("Unexpected fixed detector")
    return metadata["development"], float(detector["threshold"])


def validate_trace(trace, path, start, pulse, verify_velocity):
    force = np.zeros((FINAL_FRAME, 3))
    force[start:start + pulse["duration"]] = np.asarray(pulse["direction"]) * pulse["strength"]
    np.testing.assert_array_equal(trace["applied_force_world_n"], force, err_msg=str(path))
    np.testing.assert_array_equal(trace["applied_x_n"], force[:, 0], err_msg=str(path))
    np.testing.assert_array_equal(trace["executed_action"], trace["nominal_action"], err_msg=str(path))
    if (trace["alarm"].any() or np.any(trace["regrasp_command"][:-1] != 0)
            or not set(trace["mode"]).issubset({"warmup", "turn", "terminal"})):
        raise ValueError(f"Unexpected archived alarm or correction in {path}")
    if verify_velocity:
        if np.any(trace["light_grip_command"][:-1] != 0) or trace["burst_grip_active"][:-1].any():
            raise ValueError(f"Unexpected closure in {path}")
    elif trace["scheduled_regrasp"][:-1].any():
        raise ValueError(f"Unexpected scheduled closure in {path}")
    counts, onsets = support_events(trace["contact_force_n"])
    np.testing.assert_array_equal(trace["supporting_fingers"], counts, err_msg=str(path))
    np.testing.assert_array_equal(trace["support_loss_onset"], onsets, err_msg=str(path))
    time = trace["time_s"]
    if len(time) != FINAL_FRAME + 1 or len(trace["eligible_gate"]) != FINAL_FRAME:
        raise ValueError(f"Unexpected frame count in {path}")
    dt = round(float(np.median(np.diff(time))), 9)
    np.testing.assert_allclose(np.diff(time), dt, atol=REPLAY_ATOL, rtol=0, err_msg=str(path))
    velocity = np.diff(trace["cube_position_palm_m"], axis=0) / dt
    speed_change = np.r_[np.nan, np.nan, np.linalg.norm(np.diff(velocity, axis=0), axis=1)[:-1]]
    if verify_velocity:
        np.testing.assert_allclose(trace["velocity_change_m_s"][:-1], speed_change,
                                   atol=REPLAY_ATOL, rtol=0, err_msg=str(path))
    return counts, onsets, speed_change, dt


def load_split(root, split, config, groups, model_data):
    name, seeds = SOURCES[split]
    by_episode = {}
    prefixes = {}
    prefix_fields = ("time_s", "observation", "cube_pose", "cube_position_palm_m", "contact_force_n", "eligible_gate")
    for friction in FRICTIONS:
        folder = root / name / f"mu-{friction:.2f}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file) if row["method"] == "nominal"]
        # Controls are loaded first to validate the counterfactual prefix of each perturbation.
        for row in sorted(rows, key=lambda row: (int(row["seed"]), CASES.index(row["condition"]))):
            seed, case = int(row["seed"]), row["condition"]
            key = (seed, friction, case)
            start = int(row["pulse_start_action"])
            pulse = config["pulse_config"][case]
            if (seed not in seeds or key in by_episode or start != evaluation_start(seed)
                    or float(row["pulse_strength_n"]) != pulse["strength"]
                    or int(row["pulse_duration_steps"]) != pulse["duration"]
                    or row["first_alarm_frame"] or int(row["correction_steps"]) != 0):
                raise ValueError(f"Invalid nominal row: {row}")
            path = folder / row["trace"]
            with np.load(path) as trace:
                counts, onsets, speed, dt = validate_trace(trace, path, start, pulse, split == "test")
                prefix = {field: trace[field][:start + 1] for field in prefix_fields}
                prefix["executed_action"] = trace["executed_action"][:start]
                if case == "control":
                    prefixes[seed, friction] = prefix
                else:
                    for field, expected in prefixes[seed, friction].items():
                        np.testing.assert_allclose(prefix[field], expected, atol=REPLAY_ATOL, rtol=0,
                                                   err_msg=f"{path}: {field} pre-pulse prefix")
                gate = trace["eligible_gate"]
                eligible = gate & (ALARM_FRAMES <= LAST_ALARM_FRAME)
                leads = LABEL_FRAMES[None, :] - ALARM_FRAMES[:, None]
                future_loss = np.any(onsets & (leads >= 1) & (leads <= HORIZON), axis=1)
                postpulse = np.flatnonzero(onsets & (LABEL_FRAMES > start))
                first = int(postpulse[0]) if len(postpulse) else -1
                target = first if case != "control" and start < first <= start + TARGET_WINDOW else -1
                target_eligible = bool(target >= 0 and np.any(eligible & (target - ALARM_FRAMES >= 1)
                                                             & (target - ALARM_FRAMES <= HORIZON)))
                by_episode[key] = {"seed": seed, "friction": friction, "scenario": case, "pulse_start": start,
                                   "gate": gate, "eligible": eligible, "counts": counts, "onsets": onsets,
                                   "future_loss": future_loss, "first_postpulse_loss": first, "target_frame": target,
                                   "target_eligible": target_eligible, "tactile": trace["observation"][:-1, -TOUCH_CHANNELS:],
                                   "velocity_change": speed, "step_s": dt}
    expected = {(seed, friction, case) for seed in seeds for friction in FRICTIONS for case in CASES}
    if set(by_episode) != expected:
        raise ValueError(f"Incomplete cohort in {split}")
    episodes = list(by_episode.values())
    data = {field: np.asarray([episode[field] for episode in episodes]) for field in episodes[0]}
    tactile = data.pop("tactile")
    peaks = np.stack([tactile[:, :, groups[digit]].max(axis=-1) for digit in CONTACT_GROUPS if digit != "pa"], axis=-1)
    data["persistence"] = SUPPORT_THRESHOLD_N - np.partition(peaks, -2, axis=-1)[:, :, -2]
    model, center, scale = model_data
    with torch.inference_mode():
        channels = torch.as_tensor(np.log1p(tactile), dtype=torch.float32)
        data["mlp_1"] = model((channels - center) / scale).squeeze(-1).sigmoid().numpy()
    if any(not np.isfinite(data[method][data["eligible"]]).all() for method in METHODS):
        raise ValueError(f"Missing score in common eligible window in {split}")
    return data


def decisions(data, crossing):
    first = np.where(crossing.any(axis=1), crossing.argmax(axis=1), -1)
    alarms = first >= 0
    latency = first - data["pulse_start"]
    lead = data["target_frame"] - first
    target = data["target_eligible"]
    hit = alarms & target & (lead >= 1) & (lead <= HORIZON)
    primary = hit & (lead >= 2)
    control = data["scenario"] == "control"
    false = alarms & ~data["future_loss"][np.arange(len(first)), first]
    return {"alarm_frame": first, "alarm": alarms, "target_lead": lead, "hit_1_5": hit, "hit_2_5": primary,
            "hit_postpulse_2_5": primary & (latency > 0), "hit_pre_or_at_pulse_2_5": primary & (latency <= 0),
            "hit_postpulse_1_5": hit & (latency > 0), "false_alarm": false, "control_alarm": alarms & control,
            "perturbed_pre_pulse_alarm": alarms & ~control & (latency < 0),
            "perturbed_at_pulse_alarm": alarms & ~control & (latency == 0),
            "perturbed_postpulse_alarm": alarms & ~control & (latency > 0)}


def threshold_crossings(data, method, threshold):
    return data["eligible"] & (data[method] >= threshold) if threshold is not None else np.zeros_like(data["eligible"])


def total(result, metric):
    return int(np.count_nonzero(result[metric]))


def select_threshold(data, method, baseline):
    limits = tuple(total(baseline, key) for key in ("false_alarm", "control_alarm"))
    eligible_scores = np.where(data["eligible"], data[method], -np.inf)
    # The first threshold crossing can change only at an episode's running maxima.
    previous_max = np.maximum.accumulate(eligible_scores, axis=1)[:, :-1]
    records = (eligible_scores > np.c_[np.full(len(previous_max), -np.inf), previous_max])
    candidates = np.unique(eligible_scores[records])
    best_threshold = None
    best_key = (0, 0, 0, float("inf"))
    feasible = 1  # Included no-alarm option, favored over lower thresholds in a tie.
    for threshold in candidates:
        result = decisions(data, eligible_scores >= threshold)
        false_count, control_count = (total(result, key) for key in ("false_alarm", "control_alarm"))
        if false_count > limits[0] or control_count > limits[1]:
            continue
        feasible += 1
        key = (total(result, "hit_2_5"), total(result, "hit_1_5"), -false_count, threshold)
        if key > best_key:
            best_threshold, best_key = float(threshold), key
    return {"threshold": best_threshold, "candidates_including_no_alarm": int(len(candidates) + 1),
            "feasible_including_no_alarm": feasible}


METRIC_DENOMINATORS = {
    "hit_2_5": "target", "hit_1_5": "target", "hit_postpulse_2_5": "target",
    "hit_pre_or_at_pulse_2_5": "target", "hit_postpulse_1_5": "target", "false_alarm": "episode",
    "control_alarm": "control", "alarm": "episode", "perturbed_pre_pulse_alarm": "perturbed",
    "perturbed_at_pulse_alarm": "perturbed", "perturbed_postpulse_alarm": "perturbed",
}


def denominators(data):
    control = data["scenario"] == "control"
    return {"target": data["target_eligible"], "episode": np.ones_like(control), "control": control, "perturbed": ~control}


def paired_leads(base, alternative, postpulse):
    metric = "hit_postpulse_1_5" if postpulse else "hit_1_5"
    common = base[metric] & alternative[metric]
    difference = alternative["target_lead"][common] - base["target_lead"][common]
    return {"n": len(difference), "median_alternative_minus_velocity_frames": float(np.median(difference)) if len(difference) else None,
            "wins": int(np.count_nonzero(difference > 0)), "ties": int(np.count_nonzero(difference == 0)),
            "losses": int(np.count_nonzero(difference < 0))}


def opportunity(data, base):
    target = data["target_eligible"]
    remaining = data["target_frame"][:, None] - ALARM_FRAMES
    gate = data["eligible"] & (ALARM_FRAMES > data["pulse_start"][:, None]) & (remaining >= 1) & (remaining <= HORIZON)
    earlier = ALARM_FRAMES < base["alarm_frame"][:, None]
    return {
        "postpulse_eligible_1_5": target & gate.any(axis=1),
        "postpulse_eligible_2_5": target & (gate & (remaining >= 2)).any(axis=1),
        "postpulse_earlier_than_fixed_hit_1_5": target & base["hit_1_5"] & (gate & earlier).any(axis=1),
        "postpulse_earlier_than_fixed_hit_2_5": target & base["hit_1_5"] & (gate & earlier & (remaining >= 2)).any(axis=1),
        "postpulse_2_5_when_fixed_misses_1_5": target & ~base["hit_1_5"] & (gate & (remaining >= 2)).any(axis=1),
        "postpulse_2_5_when_fixed_misses_2_5": target & ~base["hit_2_5"] & (gate & (remaining >= 2)).any(axis=1),
    }


def rates(data, results, mask, opportunities):
    denom_masks = denominators(data)
    ds = {key: int((mask & value).sum()) for key, value in denom_masks.items()}
    metrics = {}
    for method, result in results.items():
        metrics[method] = {}
        for metric, denom_key in METRIC_DENOMINATORS.items():
            n = int((mask & result[metric]).sum())
            d = ds[denom_key]
            metrics[method][metric] = {"n": n, "denominator": d, "rate": n / d if d else None}
    subset = {method: {key: value[mask] for key, value in result.items()} for method, result in results.items()}
    pairs = {method: {"all": paired_leads(subset[METHODS[0]], subset[method], False),
                      "strictly_postpulse": paired_leads(subset[METHODS[0]], subset[method], True)}
             for method in METHODS[1:]}
    return {"denominators": ds, "metrics": metrics, "paired_leads": pairs,
            "opportunities": {name: int((mask & values).sum()) for name, values in opportunities.items()}}


def bootstrap(data, results):
    seeds, inverse = np.unique(data["seed"], return_inverse=True)
    index = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(BOOTSTRAP_N, len(seeds)))
    denom_masks = denominators(data)

    def totals_by_draw(flags):
        return np.bincount(inverse, weights=flags)[index].sum(axis=1)

    estimates, deltas = {}, {}
    baseline_draws = {}
    for method, result in results.items():
        estimates[method], deltas[method] = {}, {}
        for metric, denom_key in METRIC_DENOMINATORS.items():
            denominator = totals_by_draw(denom_masks[denom_key])
            nonzero = denominator > 0
            draws = totals_by_draw(result[metric])[nonzero] / denominator[nonzero]
            estimates[method][metric] = np.percentile(draws, (2.5, 97.5)).tolist() if len(draws) else None
            if method == METHODS[0]:
                baseline_draws[metric] = draws
            else:
                diff = draws - baseline_draws[metric]
                point_delta = (result[metric].sum() - results[METHODS[0]][metric].sum())
                count = int(denom_masks[denom_key].sum())
                deltas[method][metric] = {"delta": float(point_delta) / count if count else None,
                                           "ci95": np.percentile(diff, (2.5, 97.5)).tolist() if len(diff) else None}
    return {"rate_ci95": estimates, "delta_vs_velocity_change": {method: deltas[method] for method in METHODS[1:]}}


def summarize(data, results, opportunities):
    everywhere = np.ones(len(data["seed"]), dtype=bool)
    return {
        "overall": rates(data, results, everywhere, opportunities),
        "by_scenario": {case: rates(data, results, data["scenario"] == case, opportunities) for case in CASES},
        "by_friction": {f"{mu:.2f}": rates(data, results, data["friction"] == mu, opportunities) for mu in FRICTIONS},
        "by_scenario_friction": {case: {f"{mu:.2f}": rates(data, results, (data["scenario"] == case)
                                                         & (data["friction"] == mu), opportunities)
                                        for mu in FRICTIONS} for case in CASES},
        "bootstrap": bootstrap(data, results),
        "validated_nominal_episodes": len(data["seed"]),
        "step_s": np.unique(data["step_s"]).tolist(),
    }


def field_or_blank(value):
    return int(value) if value >= 0 else ""


def export_split(split, data, crossings, results, opportunities, episode_writer, frame_writer):
    for i, seed in enumerate(data["seed"]):
        start = int(data["pulse_start"][i])
        target = int(data["target_frame"][i])
        labels = [split, seed, data["friction"][i], data["scenario"][i], start,
                  field_or_blank(data["first_postpulse_loss"][i]), field_or_blank(target), int(data["target_eligible"][i])]
        for method, result in results.items():
            frame = int(result["alarm_frame"][i])
            phase = "" if frame < 0 else "pre" if frame < start else "at" if frame == start else "post"
            lead = target - frame if min(target, frame) >= 0 else ""
            episode_writer.writerow([*labels, method, field_or_blank(frame), phase, lead,
                                     *(int(result[metric][i]) for metric in METRIC_DENOMINATORS),
                                     *(int(values[i]) for values in opportunities.values())])
        for frame in LABEL_FRAMES:
            action_exists = frame < FINAL_FRAME
            fields = [*labels, frame, data["counts"][i, frame], int(data["onsets"][i, frame]),
                      int(data["gate"][i, frame]) if action_exists else "",
                      int(data["eligible"][i, frame]) if action_exists else "",
                      int(data["future_loss"][i, frame]) if frame <= LAST_ALARM_FRAME else ""]
            for method in METHODS:
                score = data[method][i, frame] if action_exists else np.nan
                fields.extend((score if np.isfinite(score) else "",
                               int(crossings[method][i, frame]) if action_exists else "",
                               int(results[method]["alarm_frame"][i] == frame)))
            frame_writer.writerow(fields)


def plot_report(path, summary):
    fig = Figure(figsize=(10.5, 4), layout="constrained")
    fig.suptitle("Evaluación offline nominal · prueba congelada")
    top = summary["test"]["overall"]["metrics"]
    intervals = summary["test"]["bootstrap"]["rate_ci95"]
    names = ("Δv fijo", "Persistencia", "MLP táctil")
    colors = ("#2563eb", "#64748b", "#0f766e")
    axes = fig.subplots(1, 3)
    for axis, metric, title in zip(axes, ("hit_2_5", "hit_postpulse_2_5", "false_alarm"),
                                   ("Avisos 2–5 cuadros", "Avisos 2–5 tras el pulso", "Falsas alarmas")):
        values = np.asarray([top[method][metric]["rate"] for method in METHODS]) * 100
        low, high = (np.array([intervals[method][metric] for method in METHODS]) * 100).T
        axis.bar(names, values, color=colors)
        axis.vlines(np.arange(len(names)), low, high, color="#0f172a", lw=1.5)
        for k, method in enumerate(METHODS):
            datum = top[method][metric]
            axis.text(k, max(values[k], high[k]) + 0.6, f"{datum['n']}/{datum['denominator']}", ha="center", fontsize=9)
        axis.set_ylim(0, max(5, float(max(high)) * 1.15 + 1.5))
        axis.set_title(title)
        axis.set_ylabel("% · IC del 95 % por semilla")
        axis.tick_params(axis="x", labelrotation=15)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/alarm-margin-v1"))
    args = parser.parse_args()
    config, baseline_threshold = validate_sources(args.runs)
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    try:
        groups = sensor_groups(env.unwrapped)
    finally:
        env.close()
    checkpoint = args.runs / CHECKPOINT
    model_data = load_model(checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "environment": ENV_ID, "frictions": FRICTIONS, "scenarios": CASES, "drive": config["drive"],
        "sources": {split: {"archive": name, "seeds": list(seeds)} for split, (name, seeds) in SOURCES.items()},
        "pulse_config": config["pulse_config"], "pulse_start": "tune_turning_a.evaluation_start(seed)",
        "nominal_validation": "Check logged pulse vectors against protocol; exact unchanged actions, no archived alarms or "
                              "closure; archived force-derived labels recomputed; observable pre-pulse histories match "
                              "same-seed, same-friction controls to REPLAY_ATOL, including frame p. Test archived Δv verified.",
        "methods": {"velocity_change": {"nominal_threshold_m_s": baseline_threshold,
                                       "score": "norm of difference of successive backward palm-local cube velocities; uses pose"},
                    "persistence": {"score": "0.05 N minus second-highest per-finger tactile sensor maximum"},
                    "mlp_1": {"score": "sigmoid frozen Linear(92,48)-ReLU-Linear(48,1), log1p then saved center/scale",
                              "checkpoint": CHECKPOINT, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}},
        "first_alarm": "One per episode, first score >= threshold with saved causal eligible_gate and complete label horizon. "
                       "The alarm rule has no pulse timing or access to future signals.",
        "terminal_frame": FINAL_FRAME, "last_alarm_frame": LAST_ALARM_FRAME, "prediction_horizon_frames": HORIZON,
        "loss_confirmation_frames": LOSS_SAMPLES,
        "target": "First force-derived support loss strictly after pulse start, through p+12 inclusive, only in perturbed episodes "
                  "and with a common eligible frame 1–5 before onset. Any earlier alarm still consumes the one-shot alarm.",
        "primary": "First alarm 2–5 frames before the same target, including pre/at-pulse alerts. Report strictly post-pulse "
                   "2–5 as a separate outcome with the same denominator.",
        "false_alarm": "First alarm with no nominal support-loss onset 1–5 frames later, across all episodes.",
        "calibration": "Development only. Two absolute ceilings equal to fixed Δv counts (all false alarms and any control alarm). "
                       "Among feasible thresholds maximize target hits 2–5, then hits 1–5, then minimize false alarms, then choose "
                       "the highest threshold. Candidates are unique eligible per-episode running maxima and no alarm (null).",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_N, "unit": "seed, with all frictions/scenarios retained per draw",
                      "interval": "95% percentile bootstrap; paired draws for deltas vs fixed Δv"},
    })
    development = load_split(args.runs, "development", config, groups, model_data)
    baseline = decisions(development, threshold_crossings(development, METHODS[0], baseline_threshold))
    frozen = {METHODS[0]: {"threshold": baseline_threshold},
              **{method: select_threshold(development, method, baseline) for method in METHODS[1:]}}
    thresholds = {method: settings["threshold"] for method, settings in frozen.items()}
    for method in METHODS:
        result = decisions(development, threshold_crossings(development, method, thresholds[method]))
        frozen[method]["development_counts"] = {metric: total(result, metric) for metric in METRIC_DENOMINATORS}
    write_json(args.output / "thresholds-before-test.json", {
        "methods": frozen, "development_ceilings": {"false_alarm": total(baseline, "false_alarm"),
                                                     "control_alarm": total(baseline, "control_alarm")},
    })
    print(f"Thresholds frozen before test trajectories: {thresholds}", flush=True)

    test = load_split(args.runs, "test", config, groups, model_data)
    summary = {}
    labels = ["split", "seed", "friction", "scenario", "pulse_start", "first_postpulse_loss", "target_frame", "target_eligible"]
    with (args.output / "episode-alerts.csv").open("w", newline="", encoding="utf-8") as episode_file, gzip.open(
            args.output / "frame-scores-flags.csv.gz", "wt", newline="", encoding="utf-8") as frame_file:
        episode_writer, frame_writer = csv.writer(episode_file), csv.writer(frame_file)
        frame_writer.writerow([*labels, "frame", "supporting_fingers", "support_loss_onset", "eligible_gate", "eligible",
                               "loss_in_1_5", *(f"{method}_{suffix}" for method in METHODS
                                                for suffix in ("score", "threshold_crossing", "first_alarm"))])
        for split, data in (("development", development), ("test", test)):
            crossings = {method: threshold_crossings(data, method, thresholds[method]) for method in METHODS}
            results = {method: decisions(data, crossing) for method, crossing in crossings.items()}
            opportunities = opportunity(data, results[METHODS[0]])
            if split == "development":
                episode_writer.writerow([*labels, "method", "alarm_frame", "phase", "target_lead",
                                         *METRIC_DENOMINATORS, *opportunities])
            summary[split] = summarize(data, results, opportunities)
            export_split(split, data, crossings, results, opportunities, episode_writer, frame_writer)
    write_json(args.output / "summary.json", summary)
    plot_report(args.output / "alarm-margin.png", summary)


if __name__ == "__main__":
    main()
