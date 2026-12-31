"""Compare frozen speed detection with retuned speed and causal tactile fusion."""

import argparse
import csv
import gzip
import json
import time
from collections import deque
from functools import partial
from itertools import combinations
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import ENV_ID, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS, assert_replay, assert_shared_prefix
from run_closed_loop import FRAME_COLUMNS
from run_grasp_verification import FRAME_EXTRAS
from run_grip_comparison import (
    BURST_GRIP, BURST_STEPS, CONTROL_FALSE_BUDGET, DETECTION_STEPS, FRAME_FIELDS, LIGHT_GRIP, GripController, record,
)
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, run_episode, write_rows
from run_recovery_lead import bootstrap_effect
from run_resume_ramp import RAMP_STEPS, RETAIN_STEPS
from tune_turning_a import aggregate, evaluation_start, write_json
from run_explicit_forecast import mapped_rows


SEEDS = tuple(range(3100, 3164))
METHODS = ("current", "retuned_speed", "fusion")
TACTILE_HISTORY = 3
VELOCITY_GRID = (.008, .010, .012, .014, .016, .018, .020, .024, .028, .034, .040, .050)
UNLOADING_GRID = (.08, .15, .25, .40, .60, .80)
FUSION_FIELDS = ("tactile_unloading_ratio", "strong_velocity_route", "velocity_and_tactile_route", "frames_from_pulse_start")


def tactile_unloading(current, prior):
    supported = prior >= SUPPORT_THRESHOLD_N
    loss = (prior - current) / np.maximum(prior, SUPPORT_THRESHOLD_N)
    return np.max(np.where(supported, np.maximum(loss, 0), 0), axis=-1)


class FusionController(GripController):
    def __init__(self, *args, detector, threshold, fusion, **kwargs):
        super().__init__(*args, variant="brief", scorer="velocity_change", threshold=threshold, **kwargs)
        self.detector, self.fusion = detector, fusion
        self.tactile_history = deque(maxlen=TACTILE_HISTORY)
        self.unloading, self.strong_route, self.joint_route = [], [], []

    def detector_score(self, speed, velocity_change, peaks):
        ratio = np.nan
        if len(self.tactile_history) == TACTILE_HISTORY:
            ratio = float(tactile_unloading(peaks, np.median(self.tactile_history, axis=0)))
        self.tactile_history.append(peaks)
        strong = velocity_change / self.fusion["velocity_high"]
        joint = np.minimum(velocity_change / self.fusion["velocity_low"], ratio / self.fusion["unloading"])
        self.unloading.append(ratio)
        self.strong_route.append(bool(strong >= 1))
        self.joint_route.append(bool(joint >= 1))
        return float(np.fmax(strong, joint)) if self.detector == "fusion" else velocity_change


def load_development(sources, coefficients):
    data = {"source": [], "case": [], "start": [], "gate": [], "velocity": [], "unloading": []}
    env = gym.make(ENV_ID)
    try:
        by_finger = sensor_groups(env.unwrapped)
    finally:
        env.close()
    for source in sources:
        for coefficient in coefficients:
            folder = source / f"mu-{coefficient:.2f}"
            with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
                rows = [row for row in csv.DictReader(file) if row["method"] == "nominal"]
            for row in rows:
                with np.load(folder / row["trace"]) as trace:
                    dt = round(float(np.median(np.diff(trace["time_s"]))), 9)
                    velocity = np.diff(trace["cube_position_palm_m"], axis=0) / dt
                    velocity_change = np.linalg.norm(np.diff(velocity, axis=0), axis=1)
                    tactile = trace["observation"][:-1, -TOUCH_CHANNELS:]
                    peaks = np.stack([tactile[:, by_finger[digit]].max(axis=1) for digit in ACTUATORS], axis=-1)
                    history = np.lib.stride_tricks.sliding_window_view(peaks, TACTILE_HISTORY, axis=0)
                    unloading = tactile_unloading(peaks[TACTILE_HISTORY:], np.median(history[:-1], axis=-1))
                    data["gate"].append(trace["eligible_gate"])
                    data["velocity"].append(np.r_[np.nan, np.nan, velocity_change[:-1]])
                    data["unloading"].append(np.r_[np.full(TACTILE_HISTORY, np.nan), unloading])
                data["source"].append(source.name)
                data["case"].append(row["condition"])
                data["start"].append(int(row["pulse_start_action"]))
    return {key: np.asarray(values) for key, values in data.items()}


def detector_report(data, fires, settings):
    fired = np.any(fires, axis=1)
    latency = np.argmax(fires, axis=1) - data["start"]
    disturbed = data["case"] != "control"
    counts = {}
    for block in np.unique(data["source"]):
        control = (data["source"] == block) & ~disturbed
        counts[block] = {"alarms": int((fired & control).sum()), "trials": int(control.sum())}
    return {
        **settings, "control": counts, "false_alarms": int((fired & ~disturbed).sum()),
        "first_frame": int((fired & disturbed & (latency == 1)).sum()),
        "timely": int((fired & disturbed & (latency > 0) & (latency <= DETECTION_STEPS)).sum()),
        "premature": int((fired & disturbed & (latency <= 0)).sum()),
        "late": int((fired & disturbed & (latency > DETECTION_STEPS)).sum()),
        "no_alarm_disturbed": int((~fired & disturbed).sum()),
    }


def select_candidate(candidates):
    feasible = [row for row in candidates if all(entry["alarms"] <= CONTROL_FALSE_BUDGET * entry["trials"]
                                                for entry in row["control"].values())]
    return min(feasible, key=lambda row: (-row["first_frame"], -row["timely"], row["false_alarms"],
                                        row["premature"], row["late"]))


def calibrate(data, current_threshold):
    grid = sorted(set((*VELOCITY_GRID, current_threshold)))
    velocity, unloading, gate = data["velocity"], data["unloading"], data["gate"]
    speed = [detector_report(data, gate & (velocity >= value), {"threshold": value}) for value in grid]
    fusion = []
    for high in grid:
        for low in grid:
            if low >= high:
                continue
            for ratio in UNLOADING_GRID:
                fired = gate & ((velocity >= high) | ((velocity >= low) & (unloading >= ratio)))
                fusion.append(detector_report(data, fired, {"velocity_high": high, "velocity_low": low, "unloading": ratio}))
    return {
        "current": next(row for row in speed if row["threshold"] == current_threshold),
        "retuned_speed": select_candidate(speed), "fusion": select_candidate(fusion),
        "speed_grid": speed, "fusion_grid": fusion,
    }


def record_trial(output, writer, seed, case, detector, start, pulse, episode):
    run, agent, _ = episode
    extras = dict(zip(FUSION_FIELDS, (
        np.r_[agent.unloading, np.nan], np.r_[agent.strong_route, False], np.r_[agent.joint_route, False],
        np.arange(len(run.time)) - start,
    )))
    row = record(output, writer, seed, case, "brief", start, pulse, episode, method=detector, extra_signals=extras)
    alarm = row["first_alarm_frame"]
    latency = row["latency_steps"]
    row.update(
        alarmed=alarm is not None, first_frame=latency == 1,
        timely=bool(latency is not None and 1 <= latency <= DETECTION_STEPS),
        premature=bool(latency is not None and latency <= 0),
        tactile_route_required=bool(detector == "fusion" and alarm is not None and not agent.strong_route[alarm]),
        tactile_unloading_at_alarm=float(agent.unloading[alarm]) if alarm is not None else None,
    )
    if row["tactile_route_required"]:
        assert agent.joint_route[alarm]
    return row


def verify_pair(first, second):
    a, left, _ = first
    b, right, _ = second
    alarms = [frame for frame in (left.pause_frame, right.pause_frame) if frame is not None]
    cut = min(alarms) if alarms else STEPS
    assert_shared_prefix(a, b, cut)
    np.testing.assert_array_equal(a.actions[:cut], b.actions[:cut])
    np.testing.assert_array_equal(a.applied_force, b.applied_force)
    np.testing.assert_array_equal(left.grip_digits, right.grip_digits)
    if left.pause_frame == right.pause_frame:
        assert_replay(a, b)
    return int(left.pause_frame == right.pause_frame)


def run_coefficient(output, coefficient, *, common, initial_states, previous):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, prefixes, replays, same_alarms, archived_replays = [], 0, 0, 0, 0
    try:
        raw = env.unwrapped
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        groups = sensor_groups(raw)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)
        pulses, drive, frozen = common
        thresholds = {"current": frozen["current"]["threshold"], "retuned_speed": frozen["retuned_speed"]["threshold"],
                      "fusion": 1.}
        controllers = {name: partial(FusionController, detector=name, threshold=threshold, fusion=frozen["fusion"])
                       for name, threshold in thresholds.items()}

        def execute(seed, case, detector):
            return run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                               evaluation_start(seed), pulses[case], controller=controllers[detector], reset_scene=reset_scene)

        if coefficient == 1.:
            run, agent, _ = execute(2916, "upward", "current")
            with np.load(previous / "mu-1.00/traces/2916-upward-brief.npz") as archived:
                for key, value in (("observation", run.states), ("executed_action", run.actions),
                                   ("trigger_score", agent.scores), ("alarm", agent.alarms)):
                    np.testing.assert_array_equal(archived[key], value)
            archived_replays += 1
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS,
                                                    *FUSION_FIELDS])
            writer.writeheader()
            for index, seed in enumerate(SEEDS, start=1):
                start, controls = evaluation_start(seed), {}
                for case in CASES:
                    episodes = {name: execute(seed, case, name) for name in METHODS}
                    for pair in combinations(episodes.values(), 2):
                        same_alarms += verify_pair(*pair)
                        prefixes += 1
                    for name, episode in episodes.items():
                        run, agent, _ = episode
                        np.testing.assert_array_equal(run.states[0], initial_states.setdefault(seed, run.states[0].copy()))
                        if case == "control":
                            controls[name] = run
                        else:
                            assert_shared_prefix(controls[name], run, start)
                        if index == 1 and case == "upward":
                            duplicate = execute(seed, case, name)
                            assert_replay(run, duplicate[0])
                            np.testing.assert_array_equal(agent.unloading, duplicate[1].unloading)
                            np.testing.assert_array_equal(agent.alarms, duplicate[1].alarms)
                            replays += 1
                        rows.append(record_trial(output, writer, seed, case, name, start, pulses[case], episode))
                if index % 16 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"paired_prefixes": prefixes, "same_alarm_pairs": same_alarms, "replays": replays,
                  "archived_replays": archived_replays, "trials": len(rows), "frames": len(rows) * (STEPS + 1)}


def detection_metrics(rows):
    controls = [row for row in rows if row["condition"] == "control"]
    disturbed = [row for row in rows if row["condition"] != "control"]
    latencies = [row["latency_steps"] for row in disturbed if row["latency_steps"] is not None]
    valid = [latency for latency in latencies if latency > 0]
    return {
        "controls": len(controls), "false_alarms": sum(row["alarmed"] for row in controls),
        "false_alarm_frames": [row["first_alarm_frame"] for row in controls if row["alarmed"]],
        "disturbed": len(disturbed), "first_frame": sum(row["first_frame"] for row in disturbed),
        "timely": sum(row["timely"] for row in disturbed),
        "premature": sum(row["premature"] for row in disturbed),
        "late": sum(latency > DETECTION_STEPS for latency in valid),
        "no_alarm": sum(not row["alarmed"] for row in disturbed),
        "late_frame_histogram": {str(step): valid.count(step) for step in sorted(set(valid))},
        "median_valid_latency_frames": float(np.median(valid)) if valid else None,
        "activations_requiring_tactile": sum(row["tactile_route_required"] for row in rows),
    }


def summarize(rows):
    by_method = {name: [row for row in rows if row["method"] == name] for name in METHODS}
    tables = {name: {(row["coefficient"], row["seed"], row["condition"]): row for row in values}
              for name, values in by_method.items()}
    comparisons = {}
    for candidate, reference in (("fusion", "current"), ("retuned_speed", "current"), ("fusion", "retuned_speed")):
        controls, disturbed = [], []
        for key, row in tables[candidate].items():
            group = controls if row["condition"] == "control" else disturbed
            group.append((row, tables[reference][key]))
        comparisons[f"{candidate}_minus_{reference}"] = {
            "false_alarm_delta": bootstrap_effect(controls, "alarmed"),
            **{name: bootstrap_effect(disturbed, name) for name in
               ("first_frame", "timely", "premature", "dropped", "recovered_by_deadline",
                "recovery_and_goal", "final_yaw_error_deg")},
        }
    return {
        "detection": {name: detection_metrics(values) for name, values in by_method.items()},
        "detection_by_case": {name: {case: detection_metrics([row for row in values if row["condition"] == case])
                                     for case in CASES[1:]} for name, values in by_method.items()},
        "outcomes": {name: aggregate(mapped_rows(values, name)) for name, values in by_method.items()},
        "paired": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/grip-comparison-v1"))
    parser.add_argument("--earlier", type=Path, default=Path("runs/recovery-lead-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/detector-fusion-v1"))
    args = parser.parse_args()
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    earlier = json.loads((args.earlier / "protocol.json").read_text(encoding="utf-8"))
    if set(SEEDS).intersection((*prior["seeds"], *earlier["seeds"])) or set(prior["seeds"]).intersection(earlier["seeds"]):
        raise ValueError("Both development blocks and test must use distinct seeds")
    if prior["detector"]["scorer"] != "velocity_change" or (
        prior["ramp_steps"], prior["retain_grip_steps"], prior["pause_min_steps"], prior["light_grip"],
        prior["brief_grip"], prior["brief_steps"]
    ) != (RAMP_STEPS, RETAIN_STEPS, GripController.pause_min_steps, LIGHT_GRIP, BURST_GRIP, BURST_STEPS):
        raise ValueError("The archived detector and shared correction must match the preceding benchmark")
    gym.register_envs(gymnasium_robotics)
    coefficients = prior["coefficients"]
    sources = (args.earlier, args.previous)
    frozen = calibrate(load_development(sources, coefficients), prior["detector"]["threshold"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "frozen-detectors.json", frozen)
    selected = {name: frozen[name] for name in METHODS}
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "development_sources": [str(path) for path in sources], "environment": ENV_ID,
        "seeds": SEEDS, "coefficients": coefficients, "pulse_config": prior["pulse_config"], "drive": prior["drive"],
        "detectors": selected, "tactile_history_frames": TACTILE_HISTORY, "tactile_support_floor_n": SUPPORT_THRESHOLD_N,
        "development_false_alarm_budget_per_block": CONTROL_FALSE_BUDGET, "timely_detection_frames": DETECTION_STEPS,
        "shared_correction": {name: prior[name] for name in (
            "light_grip", "brief_grip", "brief_steps", "zone", "pause_min_steps", "ramp_steps", "retain_grip_steps")},
    })
    print(f"Frozen detectors: {selected}", flush=True)
    pulses = {case: Pulse(**prior["pulse_config"][case]) for case in CASES}
    common = pulses, Drive(**prior["drive"]), frozen
    started = time.monotonic()
    initial_states, episodes, reports = {}, [], {}
    for coefficient in coefficients:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, audit = run_coefficient(folder, coefficient, common=common, initial_states=initial_states, previous=args.previous)
        for row in rows:
            row["coefficient"] = label
        episodes.extend(rows)
        reports[label] = {**summarize(rows), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": summarize(episodes), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched detector comparison: {args.output}", flush=True)


if __name__ == "__main__":
    main()
