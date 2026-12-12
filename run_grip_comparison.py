"""Compare nominal turning, continuous light grip and a causal short correction."""

import argparse
import csv
import gzip
import json
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import ENV_ID, PULSE_START_STEP, STABLE_SAMPLES, assert_replay, assert_shared_prefix
from run_closed_loop import FRAME_COLUMNS
from run_grasp_verification import FRAME_EXTRAS, ZONE_RADIUS_M, GraspCheckedController, confirmed_drop_frames, resume_signals
from run_pause_regrasp import (
    ACTUATORS, CASES, EXTRA_COLUMNS, FLEX_GAIN_PER_STEP, STEPS, Drive, Pulse, log_episode, run_episode, write_rows,
)
from run_recovery_lead import bootstrap_effect
from run_resume_ramp import RAMP_STEPS, RETAIN_STEPS
from tune_turning_a import aggregate, evaluation_start, write_json
from run_explicit_forecast import mapped_rows


SEEDS = tuple(range(2900, 2964))
METHODS = ("nominal", "continuous", "brief")
SCORERS = ("speed", "velocity_change")
LIGHT_GRIP = FLEX_GAIN_PER_STEP
BURST_STEPS = 3
BURST_GRIP = BURST_STEPS * LIGHT_GRIP
DETECTION_STEPS = 3
CONTROL_FALSE_BUDGET = .05
FRAME_FIELDS = (
    "velocity_change_m_s", "light_grip_command", "burst_grip_active", "regrasp_command", "turn_scale",
    *(f"{digit}_action_delta" for digit in ACTUATORS if digit != "th"),
)


class GripController(GraspCheckedController):
    def __init__(self, *args, variant, scorer, threshold, **kwargs):
        super().__init__(*args, arm="nominal", models=(), thresholds={}, **kwargs)
        self.variant, self.scorer, self.threshold = variant, scorer, threshold
        self.detect_position = self.detect_velocity = None
        self.velocity_changes, self.light_trace, self.burst_trace = [], [], []
        self.grip_digits = ()

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        self.capture_grasp_center(position)
        if len(self.modes) == PULSE_START_STEP:
            peak_by_digit = dict(zip(ACTUATORS, peaks))
            opposing = max((digit for digit in ACTUATORS if digit not in ("th", self.drive.digit)),
                           key=peak_by_digit.get)
            self.grip_digits = ("th", opposing)
        delta = np.nan
        if self.detect_position is not None:
            current_velocity = (position - self.detect_position) / self.dt
            if self.detect_velocity is not None:
                delta = float(np.linalg.norm(current_velocity - self.detect_velocity))
            self.detect_velocity = current_velocity
        self.detect_position = position
        self.velocity_changes.append(delta)
        score = self.detector_score(speed, delta, peaks)
        return score, bool(self.variant == "brief" and gate and score >= self.threshold)

    def detector_score(self, speed, velocity_change, peaks):
        return speed if self.scorer == "speed" else velocity_change

    def select_regrasp_joints(self):
        return tuple(self.actuators[digit] for digit in self.grip_digits)

    def paused_closure(self, elapsed):
        return BURST_GRIP if elapsed < BURST_STEPS else LIGHT_GRIP

    def __call__(self, tactile, action):
        frame = len(self.modes)
        action = super().__call__(tactile, action)
        light = LIGHT_GRIP if self.variant == "continuous" and self.grip_digits else 0.
        if light:
            joints = list(self.select_regrasp_joints())
            action[joints] = np.clip(action[joints] + light, -1.0, 1.0)
        self.light_trace.append(light)
        self.burst_trace.append(self.pause_frame is not None and frame - self.pause_frame < BURST_STEPS)
        return action


def development_traces(source, coefficients):
    data = []
    for coefficient in coefficients:
        folder = source / f"mu-{coefficient:.2f}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file) if row["method"] == "nominal"]
        for row in rows:
            with np.load(folder / row["trace"]) as trace:
                dt = round(float(np.median(np.diff(trace["time_s"]))), 9)
                velocity = np.diff(trace["cube_position_palm_m"], axis=0) / dt
                velocity_change = np.r_[np.nan, np.nan, np.linalg.norm(np.diff(velocity, axis=0), axis=1)]
                data.append((row["condition"], int(row["pulse_start_action"]), trace["eligible_gate"],
                             trace["online_relative_speed_m_s"][:-1], velocity_change[:-1]))
    return data


def calibrate_detector(source, coefficients):
    data = development_traces(source, coefficients)
    controls = sum(case == "control" for case, *_ in data)
    candidates = []
    for idx, name in enumerate(SCORERS, start=3):
        pool = np.concatenate([entry[idx][entry[2]] for entry in data])
        for threshold in np.unique(np.quantile(pool, np.linspace(0, 1, 201))):
            timely = dict.fromkeys(CASES[1:], 0)
            false_control = premature = late = 0
            latency = []
            for entry in data:
                case, start, gate = entry[:3]
                found = np.flatnonzero(gate & (entry[idx] >= threshold))
                if not found.size:
                    continue
                at = int(found[0])
                if case == "control":
                    false_control += 1
                elif at <= start:
                    premature += 1
                elif at <= start + DETECTION_STEPS:
                    timely[case] += 1
                    latency.append(at - start)
                else:
                    late += 1
            candidates.append({"scorer": name, "threshold": float(threshold), "timely": sum(timely.values()),
                               "timely_by_case": timely, "control_alarms": false_control, "pre_pulse_alarms": premature,
                               "late": late, "median_latency_steps": float(np.median(latency)) if latency else None})
    eligible = [row for row in candidates if row["control_alarms"] <= controls * CONTROL_FALSE_BUDGET]
    selected = min(eligible, key=lambda row: (-row["timely"], row["control_alarms"] + row["pre_pulse_alarms"],
                                            row["late"], -row["threshold"]))
    return {"selected": selected, "control_episodes": controls, "disturbed_episodes": len(data) - controls,
            "grid_quantiles": 201, "candidates": candidates}


def record(output, writer, seed, case, variant, start, pulse, episode, *, method=None, extra_signals=None):
    run, agent, _ = episode
    assert len(run.time) == STEPS + 1 and sum(agent.alarms) <= 1
    signals = {
        **resume_signals(run, agent, "geometry"),
        "drop_confirmed_at_frame": confirmed_drop_frames(run),
        "velocity_change_m_s": np.r_[agent.velocity_changes, np.nan],
        "light_grip_command": np.r_[agent.light_trace, np.nan],
        "burst_grip_active": np.r_[agent.burst_trace, False],
        "regrasp_command": np.r_[agent.closures, np.nan],
        "turn_scale": np.r_[agent.scales, np.nan],
    }
    delta = run.actions - np.stack(agent.nominal)
    signals.update({f"{digit}_action_delta": np.r_[delta[:, index], np.nan]
                    for digit, index in agent.actuators.items() if digit != "th"})
    if extra_signals:
        signals.update(extra_signals)
    row = log_episode(output, writer, seed, case, method or variant, start, pulse, episode, extra_signals=signals)
    alarm = row["first_alarm_frame"]
    assert alarm == agent.pause_frame
    assert sum(agent.burst_trace) == (min(STEPS - alarm, BURST_STEPS) if alarm is not None else 0)
    if alarm is not None:
        assert variant == "brief" and np.isclose(agent.closures[alarm], BURST_GRIP)
    if agent.resume_frame is not None:
        assert agent.resume_frame >= agent.pause_frame + agent.pause_min_steps
    row.update(
        opposing_digit=agent.grip_digits[1], latency_steps=alarm - start if alarm is not None and case != "control" else None,
        burst_steps=sum(agent.burst_trace), ramp_completion_frame=agent.completion_frame,
        resume_blocked_frames=int(signals["resume_blocked_by_pose"].sum()),
        resume_after_confirmed_drop=bool(agent.resume_frame is not None and signals["drop_confirmed_at_frame"][agent.resume_frame]),
    )
    return row


def run_coefficient(output, coefficient, *, common, initial_states):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, prefixes, replays = [], 0, 0
    try:
        raw = env.unwrapped
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        groups = sensor_groups(raw)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)
        pulses, drive, detector = common

        def execute(seed, case, variant):
            controller = partial(GripController, variant=variant, scorer=detector["scorer"], threshold=detector["threshold"])
            return run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                               evaluation_start(seed), pulses[case], controller=controller, reset_scene=reset_scene)

        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS])
            writer.writeheader()
            for index, seed in enumerate(SEEDS, start=1):
                start = evaluation_start(seed)
                controls = {}
                for case in CASES:
                    for variant in METHODS:
                        episode = execute(seed, case, variant)
                        run, agent, _ = episode
                        np.testing.assert_array_equal(run.states[0], initial_states.setdefault(seed, run.states[0].copy()))
                        if case == "control":
                            controls[variant] = run
                        else:
                            assert_shared_prefix(controls[variant], run, start)
                        if variant == "nominal":
                            nominal, nominal_digits = run, agent.grip_digits
                        else:
                            cut = agent.pause_frame if agent.pause_frame is not None else STEPS
                            if variant == "continuous":
                                cut = PULSE_START_STEP
                            assert_shared_prefix(nominal, run, cut)
                            np.testing.assert_array_equal(nominal.actions[:cut], run.actions[:cut])
                            np.testing.assert_array_equal(nominal.applied_force, run.applied_force)
                            assert agent.grip_digits == nominal_digits
                            prefixes += 1
                        if index == 1 and case == "upward":
                            repeat = execute(seed, case, variant)
                            assert_replay(run, repeat[0])
                            np.testing.assert_array_equal(agent.burst_trace, repeat[1].burst_trace)
                            np.testing.assert_array_equal(agent.scores, repeat[1].scores)
                            replays += 1
                        rows.append(record(output, writer, seed, case, variant, start, pulses[case], episode))
                if index % 16 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"paired_prefixes": prefixes, "replays": replays, "trials": len(rows), "frames": len(rows) * (STEPS + 1)}


def summarize(rows):
    results = {method: aggregate(mapped_rows(rows, method)) for method in METHODS}
    comparisons = {}
    nominal = {(row["coefficient"], row["seed"], row["condition"]): row for row in rows if row["method"] == "nominal"}
    for method in METHODS[1:]:
        pairs = [(row, nominal[row["coefficient"], row["seed"], row["condition"]]) for row in rows if row["method"] == method]
        comparisons[method] = {}
        for case in ("disturbed", *CASES):
            group = [pair for pair in pairs if pair[0]["condition"] in (CASES[1:] if case == "disturbed" else (case,))]
            comparisons[method][case] = {
                "drops_avoided": sum(base["dropped"] and not row["dropped"] for row, base in group),
                "new_drops": sum(row["dropped"] and not base["dropped"] for row, base in group),
                "effects": {metric: bootstrap_effect(group, metric) for metric in
                            ("dropped", "recovery_and_goal", "recovered_by_deadline", "final_yaw_error_deg")},
            }
    brief = [row for row in rows if row["method"] == "brief"]
    detection = {}
    for case in ("disturbed", *CASES):
        group = [row for row in brief if row["condition"] in (CASES[1:] if case == "disturbed" else (case,))]
        delays = [row["latency_steps"] for row in group if row["latency_steps"] is not None]
        timely = [delay for delay in delays if 1 <= delay <= DETECTION_STEPS]
        detection[case] = {
            "trials": len(group), "alarms": sum(row["first_alarm_frame"] is not None for row in group),
            "timely": len(timely), "pre_pulse": sum(delay <= 0 for delay in delays),
            "late": sum(delay > DETECTION_STEPS for delay in delays),
            "median_timely_steps": float(np.median(timely)) if timely else None,
            "timely_first_observable_frame": timely.count(1),
            "ramp_resumptions": sum(row["resume_frame"] is not None for row in group),
            "resume_after_confirmed_drop": sum(row["resume_after_confirmed_drop"] for row in group),
        }
    return {"outcomes": results, "comparisons_vs_nominal": comparisons, "detector_test": detection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/recovery-lead-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/grip-comparison-v1"))
    args = parser.parse_args()
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if set(prior["seeds"]).intersection(SEEDS):
        raise ValueError("Detector development and controller test seeds must be distinct")
    zone = {"frame_anchor": PULSE_START_STEP, "radius_m": ZONE_RADIUS_M, "coordinate_frame": "palm local",
            "stable_frames_inside": STABLE_SAMPLES}
    if prior["zone"] != zone or prior["ramp_steps"] != RAMP_STEPS or prior["retain_grip_steps"] != RETAIN_STEPS or (
        prior["pause_min_steps"] != GripController.pause_min_steps
    ):
        raise ValueError("This comparison must preserve the previous verified ramp")
    coefficients = prior["coefficients"]
    development = calibrate_detector(args.previous, coefficients)
    detector = development["selected"]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "frozen-detector.json", development)
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "seeds": SEEDS, "coefficients": coefficients,
        "pulse_config": prior["pulse_config"], "drive": prior["drive"], "methods": METHODS,
        "light_grip": LIGHT_GRIP, "brief_grip": BURST_GRIP, "brief_steps": BURST_STEPS,
        "grip_digits": "thumb and strongest tactile non-turning finger at the turn anchor",
        "detector": detector, "control_false_alarm_budget": CONTROL_FALSE_BUDGET,
        "timely_detection_steps_from_pulse_start": DETECTION_STEPS, "zone": zone,
        "pause_min_steps": GripController.pause_min_steps, "ramp_steps": RAMP_STEPS, "retain_grip_steps": RETAIN_STEPS,
    })
    print(f"Frozen detector: {detector}", flush=True)
    gym.register_envs(gymnasium_robotics)
    pulses = {case: Pulse(**prior["pulse_config"][case]) for case in CASES}
    common = pulses, Drive(**prior["drive"]), detector
    initial_states, episodes, reports = {}, [], {}
    started = time.monotonic()
    for coefficient in coefficients:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, audit = run_coefficient(folder, coefficient, common=common, initial_states=initial_states)
        for row in rows:
            row["coefficient"] = label
        episodes.extend(rows)
        reports[label] = {**summarize(rows), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": summarize(episodes), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched grip comparison: {args.output}", flush=True)


if __name__ == "__main__":
    main()
