"""Validate a tactile-history gate for omitting the first-alarm regrasp."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from record_rollout import MIN_SUPPORTING_FINGERS, SUPPORT_THRESHOLD_N
from run_selective_alarm_validation import (
    ARMS, BOOTSTRAP_REPS, BOOTSTRAP_SEED, DIRECTION, ENV_ID, FIXED_THRESHOLD,
    FRICTIONS, PROFILES, STEP_S, STEPS, TACTILE_HISTORY, SelectiveDoseController,
    evaluate, read_json, write_json,
)


SEEDS = tuple(range(6600, 6984))
SMOKE_SEEDS = (6598, 6599)
MIN_LOAD_N = 1.0
MIN_SAVINGS = 0.20
MAX_UPPER_HARM = 0.02


def stable_gate_features(history):
    load = float(history[:-1].sum(axis=1).min())
    fingers = int((history >= SUPPORT_THRESHOLD_N).all(axis=0).sum())
    return {
        "stable_gate_history_min_load_n": load,
        "stable_gate_persistent_fingers": fingers,
        "stable_gate_allows_omission": load >= MIN_LOAD_N and fingers >= MIN_SUPPORTING_FINGERS,
    }


class StableSupportController(SelectiveDoseController):
    def should_intervene(self, history):
        self.gate_features = stable_gate_features(history)
        return not self.gate_features["stable_gate_allows_omission"]


def choose_stable_support(episode, alarm):
    if alarm is None:
        return "continue", dict.fromkeys((
            "stable_gate_history_min_load_n", "stable_gate_persistent_fingers", "stable_gate_allows_omission",
        ))
    _, agent, _ = episode
    history = np.asarray(agent.peaks_trace[alarm - TACTILE_HISTORY:alarm + 1])
    features = stable_gate_features(history)
    return ("continue" if features["stable_gate_allows_omission"] else "intervene"), features


def protocol(source, prior, seeds):
    return {
        "environment": ENV_ID, "source": str(source), "seeds": seeds, "frictions": FRICTIONS, "arms": ARMS,
        "drive": prior["drive"], "shared_correction": prior["shared_correction"], "filter": prior["filter"],
        "routes": prior["routes"], "fixed_alarm_threshold_m_s": FIXED_THRESHOLD,
        "maneuver": {key: prior[key] for key in ("burst_normalized", "standard_burst_frames",
                                                 "minimum_frames_between_starts")},
        "require_companion": True, "pulse_profiles_n": PROFILES, "pulse_direction_world": DIRECTION,
        "pulse_start": "evaluation_start(seed), only passed to the environment rollout",
        "selection": {
            "prior_frames": TACTILE_HISTORY, "min_sum_of_digit_peaks_n": MIN_LOAD_N,
            "persistent_fingers": MIN_SUPPORTING_FINGERS, "support_floor_n": SUPPORT_THRESHOLD_N,
            "rule": "At first alarm a, omit if each frame a-3 through a-1 has enough load and the same fingers "
                    "are above the support floor (inclusive) throughout a-3 through a. No later retry.",
        },
        "step_s": STEP_S, "terminal_frame": STEPS,
        "drop": "First depth breach sustained for the frozen consecutive-frame criterion",
        "primary": {
            "conditions": ["abrupt", "ramp"], "include_unalarmed_for_safety": True,
            "min_maneuvers_omitted_fraction_of_perturbed_alarms": MIN_SAVINGS,
            "max_exact_one_sided_95_harmful_seed_upper": MAX_UPPER_HARM,
            "harmful_seed": "Any new terminal drop vs always regrasp in the six perturbations, without offsetting saves",
            "decision": "Require both criteria to advance; retain always regrasp otherwise",
        },
        "bootstrap": {"unit": "seed, retaining all friction and scenario rows", "reps": BOOTSTRAP_REPS,
                      "seed": BOOTSTRAP_SEED, "confidence": .95},
    }


def run(output, source, prior, seeds, workers):
    write_json(output / "protocol.json", protocol(source, prior, seeds))
    report = evaluate(output, source, prior, seeds, workers, selective_class=StableSupportController,
                      choose=choose_stable_support)
    perturbed = report["primary_perturbed"]
    savings = perturbed["fraction_omitted_of_alarm_maneuvers"]
    savings_passed = savings is not None and savings >= MIN_SAVINGS
    safety_passed = perturbed["upper_one_sided_95_harm_seed"] <= MAX_UPPER_HARM
    report["decision"] = {"savings_passed": savings_passed, "safety_passed": safety_passed,
                          "advance_candidate": savings_passed and safety_passed}
    write_json(output / "summary.json", report)
    print(f"Completed matched stable support validation: {output} · {report['decision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/stable-support-gate-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    parser.add_argument("--smoke", action="store_true", help="Run out-of-cohort seeds with temporary output")
    args = parser.parse_args()
    prior = read_json(args.source / "protocol.json")
    if args.smoke:
        with TemporaryDirectory(prefix="stable-support-gate-smoke-") as sample:
            run(Path(sample), args.source, prior, SMOKE_SEEDS, args.workers)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.output, args.source, prior, SEEDS, args.workers)


if __name__ == "__main__":
    main()
