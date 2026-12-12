"""Measure angular control after the verified grasp-recovery ramp."""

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
from record_rollout import ENV_ID, assert_replay, assert_shared_prefix
from run_closed_loop import FRAME_COLUMNS, TARGET_DEG, TARGET_TOLERANCE_DEG
from run_grasp_verification import FRAME_EXTRAS
from run_grip_comparison import FRAME_FIELDS, GripController, record
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, next_drive_value, run_episode, write_rows
from run_recovery_lead import bootstrap_effect
from run_explicit_forecast import mapped_rows
from tune_turning_a import aggregate, evaluation_start, write_json


SEEDS = tuple(range(3300, 3348))
DEVELOPMENT_SEEDS = tuple(range(3100, 3164, 4))
BASELINE = "current"
WIDER = "wider_limit"
ASSIST = "second_finger"
FINGERS = ("ff", "mf", "rf")
WIDER_NEGATIVE_LIMIT = .70
FINGER_GAIN = .008
FINGER_LIMIT = .20
SELECTION_ERROR_CAP_DEG = 90.
AUTHORITY_COLUMNS = ("after_verified_ramp", "turn_command", "signed_yaw_excess_deg", "auxiliary_finger_command")


def signed_excess(yaw):
    return float((yaw - TARGET_DEG + 180) % 360 - 180)


class YawAuthorityController(GripController):
    def __init__(self, *args, authority, finger=None, sign=0, **kwargs):
        super().__init__(*args, variant="brief", scorer="velocity_change", **kwargs)
        self.authority, self.finger, self.sign = authority, finger, sign
        self.post_ramp, self.turn_trace, self.excess_trace, self.auxiliary_trace = [], [], [], []

    def after_ramp(self, frame):
        return self.completion_frame is not None and frame > self.completion_frame

    def drive_proposal(self, yaw):
        if self.authority == WIDER and self.after_ramp(len(self.modes)):
            return next_drive_value(self.drive, self.drive_value, yaw, negative_limit=WIDER_NEGATIVE_LIMIT)
        return super().drive_proposal(yaw)

    def __call__(self, tactile, action):
        frame = len(self.modes)
        action = super().__call__(tactile, action)
        active = self.after_ramp(frame)
        excess = signed_excess(self.yaws[-1])
        auxiliary = 0.
        if self.finger is not None and active:
            auxiliary = self.sign * np.clip(FINGER_GAIN * (excess - TARGET_TOLERANCE_DEG), 0., FINGER_LIMIT)
            joint = self.actuators[self.finger]
            action[joint] = np.clip(action[joint] + auxiliary, -1.0, 1.0)
        self.post_ramp.append(active)
        self.turn_trace.append(self.drive_value)
        self.excess_trace.append(excess)
        self.auxiliary_trace.append(auxiliary)
        return action


def archive_diagnosis(source, coefficients):
    total = 0
    kept, angles = [], []
    for coefficient in coefficients:
        folder = source / f"mu-{coefficient:.2f}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            group = [row for row in csv.DictReader(file) if row["method"] == BASELINE and row["condition"] == "outward"]
        total += len(group)
        for row in group:
            if row["dropped"] == "True":
                continue
            kept.append(row)
            if not row["ramp_completion_frame"]:
                continue
            frame = int(row["ramp_completion_frame"])
            with np.load(folder / row["trace"]) as trace:
                angles.append((frame, float(trace["yaw_error_deg"][frame]), float(trace["yaw_error_deg"][-1])))
    middle = np.median(angles, axis=0).tolist()
    return {"source": str(source), "outward_trials": total, "survived": len(kept), "survived_and_completed_ramp": len(angles),
            "goals": sum(row["goal_reached"] == "True" for row in kept), "median_ramp_completion_frame": middle[0],
            "median_yaw_error_at_completion_deg": middle[1], "median_final_error_in_same_trials_deg": middle[2]}


def record_trial(output, writer, seed, case, arm, start, pulse, episode, *, extra_signals=None):
    run, agent, yaw = episode
    extras = dict(zip(AUTHORITY_COLUMNS, (
        np.r_[agent.post_ramp, False], np.r_[agent.turn_trace, np.nan],
        np.r_[agent.excess_trace, signed_excess(yaw[-1])], np.r_[agent.auxiliary_trace, np.nan],
    )))
    if extra_signals:
        extras.update(extra_signals)
    row = record(output, writer, seed, case, "brief", start, pulse, episode, method=arm, extra_signals=extras)
    complete = agent.completion_frame
    row.update(
        extra_digit=agent.finger, extra_sign=agent.sign if agent.finger is not None else None,
        goal_above_at_ramp_end=bool(complete is not None and signed_excess(yaw[complete]) > TARGET_TOLERANCE_DEG),
        error_at_ramp_end_deg=abs(signed_excess(yaw[complete])) if complete is not None else None,
        negative_saturated_frames=int(np.count_nonzero(np.array(agent.post_ramp) &
                                                       (np.array(agent.turn_trace) <= -.45 + 1e-9))),
        finger_assist_frames=int(np.count_nonzero(agent.auxiliary_trace)),
    )
    return row


def verify_pair(current, other):
    first, a, _ = current
    second, b, _ = other
    assert a.pause_frame == b.pause_frame and a.resume_frame == b.resume_frame and a.completion_frame == b.completion_frame
    cut = a.completion_frame + 1 if a.completion_frame is not None else STEPS
    assert_shared_prefix(first, second, cut)
    np.testing.assert_array_equal(first.actions[:cut], second.actions[:cut])
    np.testing.assert_array_equal(first.applied_force, second.applied_force)
    if a.completion_frame is None:
        assert_replay(first, second)
    return int(np.array_equal(first.actions, second.actions))


def run_coefficient(output, coefficient, *, common, initial_states, seeds, cases, treatments, previous=None):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, pairs, same_actions, replays, archival = [], 0, 0, 0, 0
    try:
        raw = env.unwrapped
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        groups = sensor_groups(raw)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)
        pulses, drive, threshold = common
        controllers = {name: partial(YawAuthorityController, threshold=threshold, authority=name, **config)
                       for name, config in treatments.items()}

        def execute(seed, case, name):
            return run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                               evaluation_start(seed), pulses[case], controller=controllers[name], reset_scene=reset_scene)

        if previous is not None and coefficient == 1.:
            run, agent, _ = execute(3101, "lateral", BASELINE)
            with np.load(previous / "mu-1.00/traces/3101-lateral-current.npz") as archived:
                for key, values in (("observation", run.states), ("executed_action", run.actions),
                                    ("contact_force_n", run.contact_forces), ("alarm", agent.alarms)):
                    np.testing.assert_array_equal(values, archived[key])
            archival += 1
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS,
                                                    *AUTHORITY_COLUMNS])
            writer.writeheader()
            for index, seed in enumerate(seeds, start=1):
                start, control = evaluation_start(seed), {}
                for case in cases:
                    reference = execute(seed, case, BASELINE)
                    for name in treatments:
                        episode = reference if name == BASELINE else execute(seed, case, name)
                        run, agent, _ = episode
                        np.testing.assert_array_equal(run.states[0], initial_states.setdefault(seed, run.states[0].copy()))
                        if case == "control":
                            control[name] = run
                        elif control:
                            assert_shared_prefix(control[name], run, start)
                        if name != BASELINE:
                            same_actions += verify_pair(reference, episode)
                            pairs += 1
                        if previous is not None and index == 1 and case == "outward":
                            duplicate = execute(seed, case, name)
                            assert_replay(run, duplicate[0])
                            np.testing.assert_array_equal(agent.auxiliary_trace, duplicate[1].auxiliary_trace)
                            replays += 1
                        rows.append(record_trial(output, writer, seed, case, name, start, pulses[case], episode))
                if index % 12 == 0:
                    print(f"{output.parent.name}/{output.name}: {index}/{len(seeds)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"trials": len(rows), "frames": len(rows) * (STEPS + 1), "verified_prefixes": pairs,
                  "identical_action_pairs": same_actions, "replays": replays, "archived_replays": archival}


def key(row):
    return row["coefficient"], row["seed"], row["condition"]


def selected_cohort(row):
    return row["condition"] == "outward" and not row["dropped"] and row["goal_above_at_ramp_end"]


def choose_second_finger(rows, candidates):
    cohort = {key(row) for row in rows if row["method"] == BASELINE and selected_cohort(row)}
    report = {}
    if not cohort:
        raise ValueError("The archived development block needs eligible post-ramp angular errors")
    for name in candidates:
        selected = [row for row in rows if row["method"] == name and key(row) in cohort]
        penalties = [SELECTION_ERROR_CAP_DEG if row["dropped"] else min(row["final_yaw_error_deg"], SELECTION_ERROR_CAP_DEG)
                     for row in selected]
        report[name] = {"trials": len(selected), "mean_penalized_error_deg": float(np.mean(penalties)),
                        "goal": sum(row["goal_reached"] for row in selected), "drops": sum(row["dropped"] for row in selected)}
    selected = min((name for name in candidates if name not in (BASELINE, WIDER)),
                   key=lambda name: (report[name]["mean_penalized_error_deg"], report[name]["drops"], -report[name]["goal"]))
    return {"selected": selected, "configuration": candidates[selected], "cohort_trials": len(cohort), "candidates": report}


def summarize(rows, methods):
    results = {name: aggregate(mapped_rows(rows, name)) for name in methods}
    original = {key(row): row for row in rows if row["method"] == BASELINE}
    pairs = {}
    focus = {}
    for method in methods:
        selected = [(row, original[key(row)]) for row in rows if row["method"] == method]
        focus_rows = [row for row, base in selected if selected_cohort(base)]
        focus[method] = {"trials": len(focus_rows), "goals": sum(row["goal_reached"] for row in focus_rows),
                         "drops": sum(row["dropped"] for row in focus_rows),
                         "mean_final_error_deg": float(np.mean([row["final_yaw_error_deg"] for row in focus_rows]))
                         if focus_rows else None,
                         "assisted_trials": sum(row["finger_assist_frames"] > 0 for row in focus_rows),
                         "saturated_trials": sum(row["negative_saturated_frames"] > 0 for row in focus_rows)}
        if method != BASELINE:
            groups = {"disturbed": [pair for pair in selected if pair[0]["condition"] != "control"],
                      **{case: [pair for pair in selected if pair[0]["condition"] == case] for case in CASES}}
            pairs[method] = {case: {metric: bootstrap_effect(group, metric) for metric in
                                    ("dropped", "goal_reached", "recovered_by_deadline", "recovery_and_goal",
                                     "final_yaw_error_deg")} for case, group in groups.items()}
    return {"outcomes": results, "paired_vs_current": pairs, "baseline_survived_with_positive_yaw_excess": focus}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/detector-fusion-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/yaw-authority-v1"))
    args = parser.parse_args()
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if set(SEEDS).intersection(prior["seeds"]) or not set(DEVELOPMENT_SEEDS).issubset(prior["seeds"]):
        raise ValueError("Test must use new seeds and development must use the previous block")
    coefficients = prior["coefficients"]
    pulses = {case: Pulse(**prior["pulse_config"][case]) for case in CASES}
    threshold = prior["detectors"]["current"]["threshold"]
    common = pulses, Drive(**prior["drive"]), threshold
    started = time.monotonic()
    gym.register_envs(gymnasium_robotics)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "archived-diagnosis.json", archive_diagnosis(args.previous, coefficients))
    candidates = {BASELINE: {}, WIDER: {}}
    for finger in FINGERS:
        for sign in (-1, 1):
            candidates[f"assist-{finger}-{sign:+d}"] = {"finger": finger, "sign": sign}
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "detector_threshold_m_s": threshold,
        "shared_correction": prior["shared_correction"], "pulse_config": prior["pulse_config"], "drive": prior["drive"],
        "coefficients": coefficients, "selection_seeds": DEVELOPMENT_SEEDS, "test_seeds": SEEDS,
        "development_candidates": candidates, "wider_negative_limit": WIDER_NEGATIVE_LIMIT,
        "finger_gain": FINGER_GAIN, "finger_limit": FINGER_LIMIT, "selection_drop_cost_deg": SELECTION_ERROR_CAP_DEG,
        "activation": "first action after the verified ramp has fully completed",
    })
    development, dev_audits, dev_state = [], {}, {}
    (args.output / "development").mkdir()
    for coefficient in coefficients:
        label = f"{coefficient:.2f}"
        rows, dev_audits[label] = run_coefficient(args.output / "development" / f"mu-{label}", coefficient, common=common,
                                                 initial_states=dev_state, seeds=DEVELOPMENT_SEEDS, cases=("outward",),
                                                 treatments=candidates)
        for row in rows:
            row["coefficient"] = label
        development.extend(rows)
    selection = choose_second_finger(development, candidates)
    write_json(args.output / "selected-before-test.json", {**selection, "audit": dev_audits})
    print(f"Frozen second-finger setting: {selection['configuration']}", flush=True)

    methods = {BASELINE: {}, WIDER: {}, ASSIST: selection["configuration"]}
    test, reports, initial_states = [], {}, {}
    for coefficient in coefficients:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, audit = run_coefficient(folder, coefficient, common=common, initial_states=initial_states, seeds=SEEDS,
                                      cases=CASES, treatments=methods, previous=args.previous)
        for row in rows:
            row["coefficient"] = label
        test.extend(rows)
        reports[label] = {**summarize(rows, methods), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": summarize(test, methods), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched angular-control study: {args.output}", flush=True)


if __name__ == "__main__":
    main()
