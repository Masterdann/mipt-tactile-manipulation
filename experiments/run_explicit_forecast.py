"""Use frozen tactile forecasts to time one common pause-and-regrasp maneuver."""

import argparse
import csv
import gzip
import hashlib
import json
import time
from collections import deque
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

from collect_offline import sensor_groups
from evaluate_reserved_friction import COEFFICIENTS, matched_reset
from record_rollout import (
    ENV_ID, LOSS_SAMPLES, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES,
    SUPPORT_THRESHOLD_N, assert_replay, assert_shared_prefix, support_events,
)
from run_closed_loop import FRAME_COLUMNS
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, log_episode, run_episode, write_rows
from run_resume_ramp import RAMP_STEPS, RETAIN_STEPS, RampController
from train_offline import HISTORY, HORIZON, average_precision
from train_tactile_abc import build_actor, tactile_features
from tune_turning_a import aggregate, evaluation_start, paired_test, write_json
from turn_learning_task import turning_features


CALIBRATION_SEEDS = tuple(range(2200, 2232))
TEST_SEEDS = tuple(range(2300, 2348))
CURRENT_SUPPORT_TEST_SEEDS = tuple(range(2400, 2448))
ARMS = ("nominal", "reactive", "persistence", "forecast")
SCORED = ("persistence", "forecast")
FALSE_LIMIT = .15
EXPLICIT_COLUMNS = ("persistence_score", "forecast_score", "armed_for_alarm", "observer_eligible",
                    "turn_scale", "regrasp_command")


class AlarmController(RampController):
    pause_min_steps = HORIZON

    def __init__(self, raw, method, drive, groups, actuators, *, arm, models, thresholds, require_current_support=False):
        super().__init__(raw, method, drive, groups, actuators, strategy="ramp")
        self.raw, self.arm, self.models, self.thresholds = raw, arm, models, thresholds
        self.history = deque(maxlen=HISTORY)
        self.observer_scores = {key: [] for key in SCORED}
        self.armed_trace = []
        self.observer_eligible = []
        self.require_current_support = require_current_support

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        frame = len(self.modes)
        self.history.append(tactile_features(tactile))
        second = np.partition(peaks, -MIN_SUPPORTING_FINGERS)[-MIN_SUPPORTING_FINGERS]
        scores = {"persistence": SUPPORT_THRESHOLD_N - second, "forecast": np.nan}
        if frame >= PULSE_START_STEP:
            proprioception = self.raw._get_obs()["observation"][:48]
            features = turning_features(proprioception, position, self.data.xquat[self.palm],
                                        self.data.xquat[self.cube], yaw, self.drive_value, frame)
            state = torch.from_numpy(np.concatenate([features, *self.history]))
            with torch.inference_mode():
                scores["forecast"] = float(torch.stack([
                    model.auxiliary(model.features(state)).sigmoid().squeeze() for model in self.models
                ]).mean())
        for key in SCORED:
            self.observer_scores[key].append(scores[key])
        armed = self.armed and frame >= PULSE_START_STEP + STABLE_SAMPLES
        has_support = not self.require_current_support or second >= SUPPORT_THRESHOLD_N
        self.armed_trace.append(armed)
        self.observer_eligible.append(armed and has_support)
        if self.arm in SCORED:
            score = scores[self.arm]
            threshold = self.thresholds[self.arm]
            return score, bool(gate and has_support and threshold is not None and score >= threshold)
        if self.arm == "reactive":
            return super().alarm_decision(gate, speed, tactile, peaks, yaw, position)
        return np.nan, False


def observer_reference(episode):
    run, agent, _ = episode
    _, onsets = support_events(run.contact_forces)
    frames = np.arange(len(agent.modes))
    # The last eligible prediction must leave room to confirm an onset at the end of the horizon.
    valid = np.array(agent.observer_eligible) & (frames + HORIZON + LOSS_SAMPLES - 1 < len(onsets))
    future_onset = np.searchsorted(np.flatnonzero(onsets), frames + 1)
    first = np.r_[np.flatnonzero(onsets), len(onsets) + HORIZON][future_onset]
    leads = first - frames
    return agent.observer_scores, valid, leads


def alarm_frame(scores, gate, threshold):
    if threshold is None:
        return None
    crossings = np.flatnonzero(gate & (np.asarray(scores) >= threshold))
    return int(crossings[0]) if crossings.size else None


def alarm_counts(references, arm, threshold):
    leads = []
    false_alarms = 0
    before_or_at_pulse = 0
    for start, (scores, gate, lead) in references:
        first = alarm_frame(scores[arm], gate, threshold)
        if first is None:
            continue
        before_or_at_pulse += first <= start
        if lead[first] <= HORIZON:
            leads.append(int(lead[first]))
        else:
            false_alarms += 1
    opportunities = sum(np.any(gate & (lead <= HORIZON)) for _, (_, gate, lead) in references)
    return {"true_alarms": len(leads), "false_alarms": false_alarms, "alarms": len(leads) + false_alarms,
            "episodes_with_an_eligible_target": int(opportunities), "episodes": len(references),
            "alarms_at_or_before_pulse_start": before_or_at_pulse,
            "median_lead_frames_for_true_alarms": float(np.median(leads)) if leads else None}


def offline_metrics(references, arm, threshold):
    labels = np.concatenate([leads[gate] <= HORIZON for _, (_, gate, leads) in references])
    scores = np.concatenate([np.asarray(scores[arm])[gate] for _, (scores, gate, _) in references])
    return {**alarm_counts(references, arm, threshold), "eligible_frames": len(labels),
            "positive_frames": int(labels.sum()), "average_precision": average_precision(labels, scores) if labels.any() else None}


def calibrate(references):
    report = {}
    for arm in SCORED:
        scores = np.concatenate([np.asarray(scores[arm])[gate] for _, (scores, gate, _) in references])
        candidates = [*np.unique(np.quantile(scores, np.linspace(0, 1, 101))).tolist(), None]
        evaluated = [(value, alarm_counts(references, arm, value)) for value in candidates]
        threshold, _ = max(
            (entry for entry in evaluated if entry[1]["false_alarms"] <= FALSE_LIMIT * len(references)),
            key=lambda entry: (entry[1]["true_alarms"], -entry[1]["false_alarms"],
                               entry[0] if entry[0] is not None else np.inf),
        )
        report[arm] = {"threshold": threshold, **offline_metrics(references, arm, threshold),
                       "threshold_search": [{"threshold": value, **metrics} for value, metrics in evaluated]}
    return report


def alarm_trace_signals(agent):
    return dict(zip(EXPLICIT_COLUMNS, (
        np.r_[agent.observer_scores["persistence"], np.nan], np.r_[agent.observer_scores["forecast"], np.nan],
        np.r_[agent.armed_trace, False], np.r_[agent.observer_eligible, False],
        np.r_[agent.scales, np.nan], np.r_[agent.closures, np.nan],
    )))


def record(output, writer, seed, case, arm, start, pulse, episode, reference):
    run, agent, _ = episode
    row = log_episode(output, writer, seed, case, arm, start, pulse, episode, extra_signals=alarm_trace_signals(agent))
    assert len(run.time) == STEPS + 1
    assert sum(agent.alarms) <= 1
    assert agent.pause_frame == row["first_alarm_frame"]
    if agent.resume_frame is not None:
        assert agent.resume_frame - agent.pause_frame >= HORIZON
    _, valid, leads = reference
    at = row["first_alarm_frame"]
    observable = at is not None and at + HORIZON + LOSS_SAMPLES - 1 < len(run.time)
    if arm in SCORED and observable:
        assert valid[at]
    row.update(ramp_completion_frame=agent.completion_frame,
               alarm_in_evaluable_nominal_window=bool(observable),
               nominal_loss_in_next_horizon=bool(leads[at] <= HORIZON) if observable else None,
               nominal_loss_lead_frames=int(leads[at]) if observable and leads[at] <= HORIZON else None)
    return row


def run_batch(output, *, coefficient, seeds, arms, thresholds, models, drive, pulses, initial_states,
              require_current_support):
    (output / "traces").mkdir(parents=True)
    env = gym.make(ENV_ID)
    rows, references = [], {case: [] for case in CASES}
    replays = prefix_checks = 0
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *EXPLICIT_COLUMNS])
            writer.writeheader()
            for seed in seeds:
                start = evaluation_start(seed)
                for case in CASES:
                    for arm in arms:
                        controller = partial(AlarmController, arm=arm, models=models, thresholds=thresholds,
                                             require_current_support=require_current_support)
                        execute = partial(run_episode, env, seed, hold, "feedback" if arm == "nominal" else "regrasp",
                                          drive, groups, actuators, start, pulses[case], controller=controller,
                                          reset_scene=reset_scene)
                        episode = execute()
                        run, agent, _ = episode
                        key = seed, case
                        np.testing.assert_array_equal(run.states[0], initial_states.setdefault(key, run.states[0].copy()))
                        if arm == "nominal":
                            nominal = run
                            if case == "control":
                                control = run
                            else:
                                assert_shared_prefix(control, run, start)
                            reference = observer_reference(episode)
                            references[case].append((start, reference))
                        else:
                            cut = agent.pause_frame if agent.pause_frame is not None else STEPS
                            assert_shared_prefix(nominal, run, cut)
                            np.testing.assert_array_equal(nominal.actions[:cut], run.actions[:cut])
                            prefix_checks += 1
                        if seed == seeds[0] and case == "upward":
                            repeat = execute()
                            assert_replay(run, repeat[0])
                            for score in SCORED:
                                np.testing.assert_array_equal(agent.observer_scores[score], repeat[1].observer_scores[score])
                            np.testing.assert_array_equal(agent.alarms, repeat[1].alarms)
                            replays += 1
                        rows.append(record(output, writer, seed, case, arm, start, pulses[case], episode, reference))
                if (seed - seeds[0] + 1) % 12 == 0:
                    print(f"{output.name}: {seed - seeds[0] + 1}/{len(seeds)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    checks = {"exact_replays": replays, "prefixes_through_first_intervention": prefix_checks,
              "reset_state_checks": len(rows), "recorded_frames": len(rows) * (STEPS + 1)}
    return rows, references, checks


def mapped_rows(rows, arm):
    return [{"seed": row["seed"], "case": row["condition"], "goal": row["goal_reached"],
             "dropped": row["dropped"], "recovered": row["recovered_by_deadline"],
             "joint_success": row["recovery_and_goal"], "error_deg": row["final_yaw_error_deg"],
             "losses": row["losses_after_pulse"]}
            for row in rows if row["method"] == arm]


def alert_counts(rows):
    return {"interventions": sum(row["pause_frame"] is not None for row in rows),
            "resumed": sum(row["resume_frame"] is not None for row in rows),
            "before_or_at_pulse": sum(row["corrected_before_or_at_pulse"] for row in rows),
            "matched_nominal_hits": sum(row["nominal_loss_in_next_horizon"] is True for row in rows)}


def summarize(rows, references, thresholds):
    by_arm = {arm: mapped_rows(rows, arm) for arm in ARMS}
    return {
        "metrics": {arm: aggregate(entries) for arm, entries in by_arm.items()},
        "paired": {
            f"{arm}_minus_{reference}": paired_test(by_arm[reference], [by_arm[arm]])
            for arm, reference in (("reactive", "nominal"), ("persistence", "nominal"), ("forecast", "nominal"),
                                   ("forecast", "persistence"), ("forecast", "reactive"))
        },
        "alerts": {
            arm: {"disturbed": alert_counts([row for row in rows if row["method"] == arm and
                                             row["condition"] != "control"]),
                  **{case: alert_counts([row for row in rows if row["method"] == arm and row["condition"] == case])
                     for case in CASES}}
            for arm in ARMS[1:]
        },
        "offline_on_matched_nominal": {
            arm: {label: offline_metrics(group, arm, thresholds[arm])
                  for label, group in {**references, "all": sum(references.values(), [])}.items()}
            for arm in SCORED
        },
    }


def load_frozen_forecasts(source, seeds, expected_hashes):
    models, hashes = [], {}
    for seed in seeds:
        key = f"C-{seed}"
        checkpoint = source / key / "policy.pt"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if key in expected_hashes and digest != expected_hashes[key]:
            raise ValueError(f"{key} does not match the previously evaluated checkpoint")
        model = build_actor(seed)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        models.append(model.eval())
        hashes[key] = digest
    return models, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/tactile-abc-v1"))
    parser.add_argument("--require-current-support", action="store_true",
                        help="Require at least two tactile supporting fingers at prediction, on a fresh test split")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/explicit-forecast-support-v1" if args.require_current_support
                           else "runs/explicit-forecast-v1")
    test_seeds = CURRENT_SUPPORT_TEST_SEEDS if args.require_current_support else TEST_SEEDS
    source = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.previous / "frozen-before-test.json").read_text(encoding="utf-8"))
    archived = json.loads((args.previous / "summary.json").read_text(encoding="utf-8"))
    archived_hashes = archived.get("audit", {}).get("checkpoint_sha256", {})
    forecast_seeds = [trial["training_seed"] for trial in frozen["trials"] if trial["variant"] == "C"]
    if sorted(forecast_seeds) != sorted(source["training_random_seeds"]):
        raise ValueError("Every training replica must have a frozen forecast checkpoint")
    all_seeds = [*CALIBRATION_SEEDS, *TEST_SEEDS, *CURRENT_SUPPORT_TEST_SEEDS,
                 *sum(source["scenario_seed_split"].values(), [])]
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("Calibration, test and source data must have separate simulation seeds")
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    models, hashes = load_frozen_forecasts(args.previous, forecast_seeds, archived_hashes)

    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    protocol = {
        "environment": ENV_ID, "source": str(args.previous), "frozen_checkpoint_sha256": hashes,
        "arms": ARMS, "drive": source["drive"], "pulse_config": source["pulse_config"],
        "calibration_seeds": CALIBRATION_SEEDS, "calibration_coefficient": 1.0, "test_seeds": test_seeds,
        "pulse_start_action_range": [22, 30], "pulse_schedule_rng_suffix": 9, "test_coefficients": COEFFICIENTS,
        "stable_to_arm_frames": STABLE_SAMPLES, "earliest_alarm_frame": PULSE_START_STEP + STABLE_SAMPLES,
        "calibration_false_alarm_budget_per_episode": FALSE_LIMIT, "calibration_grid_quantiles": 101,
        "calibration_tie_break": ["most hits", "least false alarms", "highest threshold"],
        "forecast_horizon_frames": HORIZON, "loss_confirmation_frames": LOSS_SAMPLES,
        "interventions_per_episode_max": 1, "pause_min_steps": HORIZON, "ramp_steps": RAMP_STEPS,
        "retain_grip_steps": RETAIN_STEPS, "primary_outcome": "joint recovery and goal in disturbed trials",
        "full_gate": "Latch after online stable grasp until first alert, subject to earliest frame",
        "observers_require_current_tactile_support": args.require_current_support,
        "forecast_aggregation": "mean sigmoid score of frozen heads given runtime history",
    }
    write_json(args.output / "protocol.json", protocol)
    common = {"models": models, "drive": Drive(**source["drive"]),
              "require_current_support": args.require_current_support,
              "pulses": {case: Pulse(**source["pulse_config"][case]) for case in CASES}}
    _, references, checks = run_batch(args.output / "calibration", coefficient=1.0, seeds=CALIBRATION_SEEDS,
                                      arms=("nominal",), thresholds={}, initial_states={}, **common)
    calibration = calibrate(sum(references.values(), []))
    thresholds = {arm: calibration[arm]["threshold"] for arm in SCORED}
    write_json(args.output / "thresholds-before-test.json",
               {"thresholds": thresholds, "calibration": calibration, "audit": checks})
    print(f"Calibration complete. Frozen thresholds: {thresholds}", flush=True)

    results, initial_states = {}, {}
    for coefficient in COEFFICIENTS:
        folder = args.output / f"mu-{coefficient:.2f}"
        rows, references, audit = run_batch(folder, coefficient=coefficient, seeds=test_seeds, arms=ARMS,
                                             thresholds=thresholds, initial_states=initial_states, **common)
        report = {**summarize(rows, references, thresholds), "audit": audit}
        write_json(folder / "summary.json", report)
        results[f"{coefficient:.2f}"] = report
    for key, digest in hashes.items():
        if hashlib.sha256((args.previous / key / "policy.pt").read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{key} changed during the evaluation")
    report = {"thresholds": thresholds, "calibration_audit": checks, "coefficients": results,
              "elapsed_seconds": time.monotonic() - started}
    write_json(args.output / "summary.json", report)
    print(f"Completed all paired simulations: {args.output}", flush=True)


if __name__ == "__main__":
    main()
