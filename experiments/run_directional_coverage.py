"""Compare existing alert inputs with signed cube motion and tactile load transfer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from analyze_stable_support_frames import sensor_channels
from collect_directional_coverage import PROFILES, SPLITS
from run_alarm_intervention import ACTUATORS, STEP_S
from run_fused_coverage import features, fit, interval, predict
from run_reallocated_coverage import BASE, alarms, evaluate, export, plot, select
from run_tactile_feasibility import ENV_ID, HISTORY, STEPS, decisions, prepare
from tune_turning_a import write_json


MODELS = ("current_signals", "expanded_signals")
LABELS = ("Señales actuales", "Señales ampliadas")


def conjugate(quaternion):
    return quaternion * np.array([1.0, -1.0, -1.0, -1.0])


def multiply(left, right):
    lw, lv = left[..., :1], left[..., 1:]
    rw, rv = right[..., :1], right[..., 1:]
    scalar = lw * rw - (lv * rv).sum(axis=-1, keepdims=True)
    vector = lw * rv + rw * lv + np.cross(lv, rv)
    return np.concatenate((scalar, vector), axis=-1)


def backward_difference(signal):
    return np.diff(signal, axis=1, prepend=signal[:, :1])


def measured_channels(data, groups):
    linear = backward_difference(data["cube_in_palm_m"]) / STEP_S
    np.testing.assert_allclose(np.linalg.norm(linear[:, 1:STEPS], axis=-1),
                               data["relative_speed"][:, 1:STEPS], rtol=0, atol=1e-10)
    relative = multiply(conjugate(data["palm_quat"]), data["cube_quat"])
    increments = multiply(relative[:, 1:], conjugate(relative[:, :-1]))
    increments *= np.where(increments[..., :1] < 0, -1, 1)
    vector = increments[..., 1:]
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2 * np.arctan2(length, increments[..., :1])
    factor = np.divide(angle, length, out=np.zeros_like(angle), where=length > 1e-12)
    angular = np.pad(factor * vector / STEP_S, ((0, 0), (1, 0), (0, 0)))

    peaks = np.stack([data["tactile"][..., channels].max(axis=-1) for channels in groups], axis=-1)
    total = peaks.sum(axis=-1, keepdims=True)
    shares = np.divide(peaks, total, out=np.zeros_like(peaks), where=total > 1e-9)
    changes = backward_difference(shares)
    names = (
        *(f"linear_{axis}_m_s" for axis in "xyz"), *(f"angular_{axis}_rad_s" for axis in "xyz"),
        *(f"load_share_{digit}" for digit in ACTUATORS), *(f"load_share_change_{digit}" for digit in ACTUATORS),
    )
    return dict(zip(names, np.moveaxis(np.concatenate((linear, angular, shares, changes), axis=-1)[:, :STEPS], -1, 0)))


def input_features(data, model):
    existing = features(data, "fused")
    if model == "current_signals":
        return existing
    current = np.stack(list(data["measured_channels"].values()), axis=2)
    past = np.pad(current, ((0, 0), (HISTORY - 1, 0), (0, 0)), mode="edge")
    history = np.concatenate([past[:, start:start + STEPS] for start in range(HISTORY)], axis=2).astype(np.float32)
    return np.concatenate((existing, history), axis=2)


def load_split(root, split, groups):
    with np.load(root / split / "nominal.npz") as archive:
        data = prepare(dict(archive), SPLITS[split], groups, profiles=tuple(PROFILES), target_window=24)
    data["measured_channels"] = measured_channels(data, groups)
    return data


def effects(data, predictions):
    before = decisions(data, predictions["current_signals"][0])
    after = decisions(data, predictions["expanded_signals"][0])
    scope = data["scenario"] == "ramp20"
    compared = {"seed": data["seed"][scope]}
    report = {}
    for metric in ("post_pulse_hit_2_5", "extra_coverage"):
        delta = (after[metric].astype(int) - before[metric].astype(int))[scope]
        report[metric] = {
            "gained": int((delta > 0).sum()), "lost": int((delta < 0).sum()),
            "difference_pp_per_ramp": float(100 * delta.mean()),
            "ci_95_pp": [100 * value for value in interval(compared, delta)],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    parser.add_argument("--data", type=Path, default=Path("runs/directional-coverage-data-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/directional-coverage-v1"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    groups = sensor_channels(ENV_ID)
    frozen_path = args.output / "thresholds-before-test.json"
    if args.phase == "calibrate":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "protocol.json", {
            "seeds": {split: list(seeds) for split, seeds in SPLITS.items()}, "profiles": PROFILES,
            "history_frames": HISTORY, "pose_source": "Direct simulator pose relative to the palm",
            "candidate_inputs": "Signed linear and angular velocity, per-digit load shares and one-frame share changes",
            "primary": "Expanded signals vs current signals and original Δv on the nominal 800 ms ramp",
            "target_window_frames": 24, "useful_lead_frames": [2, 5],
            "advance": {"late_coverage": .20, "minimum_seeds": 6, "retention": .95,
                        "same_budgets": True, "positive_lower_bound_on_net_useful_gain_vs_dv": True},
        })
        training = load_split(args.data, "train", groups)
        calibration = load_split(args.data, "calibration", groups)
        frozen = {}
        for model in MODELS:
            path = args.output / f"{model}.pt"
            state = fit([training], model, feature_fn=input_features)
            torch.save(state, path)
            score = predict(calibration, model, state, feature_fn=input_features)
            trace = select(calibration, score)
            selected = trace["selected"]["joint"]
            frozen[model] = {
                "parameters": selected["parameters"], "selection": selected,
                "calibration": evaluate(calibration, alarms(calibration, score, selected["parameters"])[0]),
                "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "training_frames": state["training_frames"], "training_positive_frames": state["positive_frames"],
                "input_width": len(state["center"]),
            }
        write_json(frozen_path, frozen)
        print({model: record["parameters"] for model, record in frozen.items()}, flush=True)
        return
    frozen = json.loads(frozen_path.read_text())
    data = load_split(args.data, "test", groups)
    predictions, scores, sensitivity = {}, {}, {}
    for model in MODELS:
        path = args.output / f"{model}.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen[model]["model_sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        scores[model] = predict(data, model, state, feature_fn=input_features)
        predictions[model] = alarms(data, scores[model], frozen[model]["parameters"])
        hindsight = select(data, scores[model])["selected"]["joint"]
        sensitivity[model] = {**hindsight, "test_replay": evaluate(data, alarms(data, scores[model],
                                                                             hindsight["parameters"])[0])}
    predictions = {"reference": alarms(data, scores["current_signals"], BASE), **predictions}
    np.testing.assert_array_equal(predictions["reference"][0], data["base"])
    reports = {name: evaluate(data, result[0]) for name, result in predictions.items()}
    export(args.output, data, scores["current_signals"], predictions, extra_frame_columns={
        "expanded_score": scores["expanded_signals"], **data["measured_channels"],
    })
    plot(args.output, reports, alternatives=MODELS, labels=LABELS, filename="directional-coverage-by-frame.png")
    write_json(args.output / "summary.json", {
        "frozen_comparison": reports, "expanded_minus_current_signals": effects(data, predictions),
        "retrospective_same_budget": sensitivity,
        "retrospective_note": "Test-aware optimization, descriptive only. Frozen settings are unchanged.",
    })
    print(f"Advance to control: {reports['expanded_signals']['advance_to_control']}", flush=True)


if __name__ == "__main__":
    main()
