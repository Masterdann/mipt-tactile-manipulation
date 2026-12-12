"""Compare the existing ramp with a palm-relative pose check before resuming."""

import argparse
import csv
import gzip
import hashlib
import json
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import (
    ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES,
    assert_replay, assert_shared_prefix, support_events,
)
from run_closed_loop import DROP_DEPTH_M, FRAME_COLUMNS, RECOVERY_SPEED_M_S
from run_explicit_forecast import (
    ARMS, EXPLICIT_COLUMNS, SCORED, AlarmController, alarm_trace_signals, load_frozen_forecasts, mapped_rows,
)
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, log_episode, run_episode, write_rows
from run_resume_ramp import RAMP_STEPS, RETAIN_STEPS
from tune_turning_a import aggregate, evaluation_start, paired_test, write_json


SEEDS = tuple(range(2500, 2548))
TRIGGERS = ARMS[1:]
RAMPS = ("current", "geometry")
ZONE_RADIUS_M = .05
FRAME_EXTRAS = (
    "cube_palm_x_m", "cube_palm_y_m", "cube_palm_z_m", "grasp_anchor_distance_m", "inside_grasp_zone",
    "resume_eligible_tactile", "resume_eligible_with_pose", "resume_blocked_by_pose",
    "ramp_started", "ramp_index", "drop_confirmed_at_frame",
)


class GraspCheckedController(AlarmController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grasp_center = None

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        self.capture_grasp_center(position)
        return super().alarm_decision(gate, speed, tactile, peaks, yaw, position)

    def capture_grasp_center(self, position):
        if len(self.modes) == PULSE_START_STEP:
            self.grasp_center = position.copy()

    def resume_is_settled(self, settled, position):
        return settled and np.linalg.norm(position - self.grasp_center) <= ZONE_RADIUS_M


def stable_window(mask):
    return np.convolve(mask.astype(int), np.ones(STABLE_SAMPLES, dtype=int), mode="full")[:len(mask)] == STABLE_SAMPLES


def confirmed_drop_frames(run):
    drop_depth = run.motion.cube_above_palm_m <= -DROP_DEPTH_M
    return np.maximum.accumulate(stable_window(drop_depth))


def resume_signals(run, agent, variant):
    position = run.motion.cube_in_palm_m
    distance = np.linalg.norm(position - position[PULSE_START_STEP], axis=1)
    inside = distance <= ZONE_RADIUS_M
    frames = np.arange(len(run.time))
    pause, resume = agent.pause_frame, agent.resume_frame
    pending = (frames >= pause + agent.pause_min_steps) if pause is not None else np.zeros(len(frames), dtype=bool)
    pending &= frames < len(agent.modes)
    if resume is not None:
        pending &= frames <= resume
    low_speed = np.r_[np.asarray(agent.speeds) <= RECOVERY_SPEED_M_S, False]
    tactile = (np.r_[agent.counts, 0] >= MIN_SUPPORTING_FINGERS) & low_speed
    tactile_ready = pending & stable_window(tactile)
    verified_ready = tactile_ready & stable_window(inside)
    would_resume = np.flatnonzero(verified_ready if variant == "geometry" else tactile_ready)
    assert resume == (int(would_resume[0]) if would_resume.size else None)
    signals = {
        "cube_palm_x_m": position[:, 0], "cube_palm_y_m": position[:, 1], "cube_palm_z_m": position[:, 2],
        "grasp_anchor_distance_m": distance, "inside_grasp_zone": inside,
        "resume_eligible_tactile": tactile_ready, "resume_eligible_with_pose": verified_ready,
        "resume_blocked_by_pose": tactile_ready & ~verified_ready & (variant == "geometry"),
        "ramp_started": frames == resume if resume is not None else np.zeros(len(frames), dtype=bool),
        "ramp_index": np.r_[agent.progress_trace, -1],
    }
    return signals


def record(output, writer, seed, case, trigger, variant, start, pulse, episode):
    run, agent, _ = episode
    assert len(run.time) == STEPS + 1 and sum(agent.alarms) <= 1
    signals = resume_signals(run, agent, variant)
    support, _ = support_events(run.contact_forces)
    drop_confirmed = confirmed_drop_frames(run)
    signals["drop_confirmed_at_frame"] = drop_confirmed
    row = log_episode(output, writer, seed, case, f"{trigger}-{variant}", start, pulse, episode,
                      extra_signals={**alarm_trace_signals(agent), **signals})
    resume = agent.resume_frame
    row.update(
        trigger=trigger, ramp=variant, ramp_completion_frame=agent.completion_frame,
        alarm_to_resume_frames=resume - agent.pause_frame if resume is not None else None,
        pose_guard_wait_frames=int(signals["resume_blocked_by_pose"].sum()),
        resume_after_confirmed_drop=resume is not None and bool(drop_confirmed[resume]),
        resume_zero_contacts=resume is not None and bool(support[resume] == 0),
        resume_without_three_contact_frames=resume is not None and bool(np.any(
            support[resume - STABLE_SAMPLES + 1:resume + 1] < MIN_SUPPORTING_FINGERS)),
        distance_at_resume_m=float(signals["grasp_anchor_distance_m"][resume]) if resume is not None else None,
    )
    assert row["first_alarm_frame"] == agent.pause_frame
    if row["first_drop_frame"] is not None:
        assert np.flatnonzero(drop_confirmed)[0] == row["first_drop_frame"] + STABLE_SAMPLES - 1
    return row


def verify_pair(current, checked):
    first, a, _ = current
    second, b, _ = checked
    assert a.pause_frame == b.pause_frame
    if b.resume_frame is not None:
        assert a.resume_frame is not None and a.resume_frame <= b.resume_frame
    cut = a.resume_frame if a.resume_frame is not None else STEPS
    assert_shared_prefix(first, second, cut)
    np.testing.assert_array_equal(first.actions[:cut], second.actions[:cut])
    prefix = min(cut + 1, STEPS)
    np.testing.assert_array_equal(a.alarms, b.alarms)
    for name in SCORED:
        np.testing.assert_array_equal(a.observer_scores[name][:prefix], b.observer_scores[name][:prefix])
    if a.resume_frame == b.resume_frame:
        assert_replay(first, second)
    return int(a.resume_frame != b.resume_frame)


def replay_legacy(previous, episode):
    run, agent, _ = episode
    path = previous / "mu-1.00/traces/2410-outward-forecast.npz"
    with np.load(path) as old:
        for key, actual in (("observation", run.states), ("executed_action", run.actions),
                            ("contact_force_n", run.contact_forces), ("alarm", agent.alarms),
                            ("forecast_score", np.r_[agent.observer_scores["forecast"], np.nan])):
            np.testing.assert_array_equal(actual, old[key])
        ramp_frames = np.flatnonzero(old["mode"] == "resume_ramp")
        assert agent.resume_frame == (int(ramp_frames[0]) if ramp_frames.size else None)


def run_coefficient(output, coefficient, *, common, initial_states, previous):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, changed, replays, legacy_checks = [], 0, 0, 0
    try:
        raw = env.unwrapped
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        groups = sensor_groups(raw)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)
        drive, pulses = common["drive"], common["pulses"]
        controllers = {
            (trigger, variant): partial(controller, arm=trigger, models=common["models"], thresholds=common["thresholds"],
                                        require_current_support=True)
            for trigger in TRIGGERS
            for variant, controller in zip(RAMPS, (AlarmController, GraspCheckedController))
        }

        def execute(seed, case, trigger, variant):
            return run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                               evaluation_start(seed), pulses[case], controller=controllers[trigger, variant],
                               reset_scene=reset_scene)

        if coefficient == 1.0:
            replay_legacy(previous, execute(2410, "outward", "forecast", "current"))
            legacy_checks += 1
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *EXPLICIT_COLUMNS, *FRAME_EXTRAS])
            writer.writeheader()
            for index, seed in enumerate(SEEDS, start=1):
                start = evaluation_start(seed)
                for case in CASES:
                    for trigger in TRIGGERS:
                        pair = [execute(seed, case, trigger, variant) for variant in RAMPS]
                        changed += verify_pair(*pair)
                        for variant, episode in zip(RAMPS, pair):
                            state = episode[0].states[0]
                            np.testing.assert_array_equal(state, initial_states.setdefault(seed, state.copy()))
                            if index == 1 and case == "upward":
                                repeated = execute(seed, case, trigger, variant)
                                assert_replay(episode[0], repeated[0])
                                for key in SCORED:
                                    np.testing.assert_array_equal(episode[1].observer_scores[key],
                                                                  repeated[1].observer_scores[key])
                                assert episode[1].resume_frame == repeated[1].resume_frame
                                replays += 1
                            rows.append(record(output, writer, seed, case, trigger, variant, start, pulses[case], episode))
                if index % 12 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    checks = {"paired_prefixes": len(rows) // 2, "reset_state_checks": len(rows), "changed_resume_pairs": changed,
              "replays": replays, "archived_trajectory_replays": legacy_checks,
              "frames": len(rows) * (STEPS + 1)}
    return rows, checks


def resume_counts(rows):
    resumed = [row for row in rows if row["resume_frame"] is not None]
    delays = [row["alarm_to_resume_frames"] for row in resumed]
    return {
        "episodes": len(rows),
        "alerted": sum(row["pause_frame"] is not None for row in rows),
        "resumed": len(resumed),
        "finished_ramp": sum(row["ramp_completion_frame"] is not None for row in rows),
        "after_confirmed_drop": sum(row["resume_after_confirmed_drop"] for row in rows),
        "zero_contacts": sum(row["resume_zero_contacts"] for row in rows),
        "without_three_contact_frames": sum(row["resume_without_three_contact_frames"] for row in rows),
        "episodes_blocked_at_least_once": sum(row["pose_guard_wait_frames"] > 0 for row in rows),
        "median_alarm_to_resume_steps": float(np.median(delays)) if delays else None,
    }


def compare_resumes(current, checked):
    by_key = {(row["seed"], row["condition"]): row for row in checked}
    delays, prevented = [], 0
    for row in current:
        first = row["resume_frame"]
        second = by_key[row["seed"], row["condition"]]["resume_frame"]
        if first is not None and second is None:
            prevented += 1
        elif first is not None and second > first:
            delays.append(second - first)
    return {"delayed_but_resumed": len(delays), "prevented_until_end": prevented,
            "delay_steps_median": float(np.median(delays)) if delays else None}


def summarize(rows, checks):
    report = {}
    for trigger in TRIGGERS:
        selected = {variant: [row for row in rows if row["method"] == f"{trigger}-{variant}"] for variant in RAMPS}
        metrics = {variant: mapped_rows(group, f"{trigger}-{variant}") for variant, group in selected.items()}
        report[trigger] = {
            "outcomes": {variant: aggregate(group) for variant, group in metrics.items()},
            "geometry_minus_current": paired_test(metrics["current"], [metrics["geometry"]]),
            "resume_all": {variant: resume_counts(group) for variant, group in selected.items()},
            "resume_disturbed": {variant: resume_counts([row for row in group if row["condition"] != "control"])
                                 for variant, group in selected.items()},
            "paired_resumption": compare_resumes(selected["current"], selected["geometry"]),
        }
    return {"triggers": report, "audit": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/explicit-forecast-support-v1"))
    parser.add_argument("--checkpoints", type=Path, help="Override the source of the three frozen forecast checkpoints")
    parser.add_argument("--output", type=Path, default=Path("runs/grasp-verification-v1"))
    args = parser.parse_args()
    previous = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    thresholds = json.loads((args.previous / "thresholds-before-test.json").read_text(encoding="utf-8"))["thresholds"]
    if not previous["observers_require_current_tactile_support"] or any(thresholds.get(key) is None for key in SCORED):
        raise ValueError("Both original score-based alarms with their tactile gate must be active")
    if previous["pause_min_steps"] != AlarmController.pause_min_steps or previous["ramp_steps"] != RAMP_STEPS or (
        previous["retain_grip_steps"] != RETAIN_STEPS or previous["pulse_schedule_rng_suffix"] != 9
    ):
        raise ValueError("The current ramp and pulse schedule must match the frozen comparison")
    source = args.checkpoints or Path(previous["source"])
    training = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    hashes = previous["frozen_checkpoint_sha256"]
    used = {*previous["calibration_seeds"], *previous["test_seeds"], *sum(training["scenario_seed_split"].values(), [])}
    if used.intersection(SEEDS):
        raise ValueError("Evaluation seeds must be fresh")
    if set(hashes) != {f"C-{seed}" for seed in training["training_random_seeds"]}:
        raise ValueError("The checkpoint list must match the previous ensemble")
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    models, _ = load_frozen_forecasts(source, training["training_random_seeds"], hashes)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "environment": ENV_ID, "previous": str(args.previous), "checkpoint_source": str(source),
        "frozen_checkpoint_sha256": hashes, "thresholds": thresholds, "test_seeds": SEEDS,
        "source_trigger_protocol": previous, "triggers": TRIGGERS, "ramps": RAMPS,
        "zone": {"frame_anchor": PULSE_START_STEP, "radius_m": ZONE_RADIUS_M,
                 "coordinate_frame": "palm local", "stable_frames_inside": STABLE_SAMPLES},
        "primary_outcomes": ["resume after a confirmed drop", "joint recovery and goal in disturbed trials"],
    }
    write_json(args.output / "protocol.json", protocol)
    common = {"models": models, "thresholds": thresholds, "drive": Drive(**previous["drive"]),
              "pulses": {case: Pulse(**previous["pulse_config"][case]) for case in CASES}}
    results, initial_states = {}, {}
    for coefficient in previous["test_coefficients"]:
        key = f"{coefficient:.2f}"
        folder = args.output / f"mu-{key}"
        rows, checks = run_coefficient(folder, coefficient, common=common, initial_states=initial_states, previous=args.previous)
        results[key] = summarize(rows, checks)
        write_json(folder / "summary.json", results[key])
    for key, digest in hashes.items():
        assert hashlib.sha256((source / key / "policy.pt").read_bytes()).hexdigest() == digest
    write_json(args.output / "summary.json", {
        "coefficients": results, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed all paired simulations: {args.output}", flush=True)


if __name__ == "__main__":
    main()
