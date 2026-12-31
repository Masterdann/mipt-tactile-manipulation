"""Exploratory ablation of the final offline alert: touch only, cube pose only, and both.

Reuses the splits, training loop and calibration rule of run_directional_coverage.py. The test cohort was
already opened by that study, so these numbers describe a hypothesis and confirm nothing.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import run_fused_coverage as fused
from analyze_stable_support_frames import sensor_channels
from run_directional_coverage import load_split
from run_reallocated_coverage import alarms, evaluate, select
from run_tactile_feasibility import ENV_ID, FRAME, HISTORY, STEPS
from tune_turning_a import write_json


INPUTS = ("touch", "pose", "touch_and_pose")
TRAINING_SEEDS = tuple(range(100, 105))


def history(signals):
    past = np.pad(signals, ((0, 0), (HISTORY - 1, 0), (0, 0)), mode="edge")
    return np.concatenate([past[:, i:i + STEPS] for i in range(HISTORY)], axis=2).astype(np.float32)


def input_features(data, inputs):
    channels = data["measured_channels"]

    def select_channels(*prefixes):
        return history(np.stack([v for k, v in channels.items() if k.startswith(prefixes)], axis=2))

    parts = []
    if inputs != "pose":
        parts += [data["features"], select_channels("load_share")]
    if inputs != "touch":
        parts += [fused.features(data, "kinematic"), select_channels("linear", "angular")]
    return np.concatenate(parts, axis=2)


def frame_labels(data):
    base, lead = data["base"][:, None], data["target"][:, None] - FRAME
    mask = data["eligible"] & ((base < 0) | (FRAME < base))
    positive = fused.late_losses(data)[:, None] & (FRAME > data["pulse_start"][:, None]) & (lead >= 2) & (lead <= 5)
    return mask, positive


def average_precision(positive, score):
    ranked = positive[np.argsort(-score, kind="stable")]
    return float((np.cumsum(ranked) / np.arange(1, len(ranked) + 1))[ranked].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/directional-coverage-data-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/touch-pose-ablation-v1"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    groups = sensor_channels(ENV_ID)
    train, calibration, test = (load_split(args.data, split, groups) for split in ("train", "calibration", "test"))
    mask, positive = frame_labels(test)
    report = {
        "status": "Exploratory. The test cohort was already used by directional-coverage-v1.",
        "positive_frame_rate": float(positive[mask].mean()),
        "calibration_useful_reference_alerts": evaluate(calibration, calibration["base"])["baseline_useful"],
        "results": {},
    }
    for inputs in INPUTS:
        runs = []
        for seed in TRAINING_SEEDS:
            fused.RNG_SEED = seed
            state = fused.fit([train], inputs, feature_fn=input_features)
            scores = {name: fused.predict(data, inputs, state, feature_fn=input_features)
                      for name, data in (("calibration", calibration), ("test", test))}
            settings = select(calibration, scores["calibration"])["selected"]["joint"]["parameters"]
            result = evaluate(test, alarms(test, scores["test"], settings)[0])
            runs.append({"training_seed": seed, "average_precision": average_precision(positive[mask], scores["test"][mask]),
                         **{key: result[key] for key in ("late_losses", "late_covered", "budgets", "budget_passed",
                                                         "baseline_useful", "useful_retained", "rule_useful")}})
            print(inputs, runs[-1], flush=True)
        report["results"][inputs] = runs
    write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
