"""Route a post-ramp angular correction to tactile-supported fingers."""

import argparse
import csv
import gzip
import json
import time
from collections import deque
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import (
    CONTACT_GROUPS, ENV_ID, MIN_SUPPORTING_FINGERS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N,
    assert_replay, assert_shared_prefix,
)
from run_closed_loop import FRAME_COLUMNS, TARGET_TOLERANCE_DEG
from run_grasp_verification import FRAME_EXTRAS
from run_grip_comparison import FRAME_FIELDS
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, run_episode, write_rows
from run_yaw_authority import (
    AUTHORITY_COLUMNS, BASELINE, FINGERS, FINGER_GAIN, FINGER_LIMIT, SELECTION_ERROR_CAP_DEG,
    YawAuthorityController, key, record_trial, selected_cohort, summarize, verify_pair,
)
from tune_turning_a import evaluation_start, write_json


SEEDS = tuple(range(3500, 3564))
DEVELOPMENT_SEEDS = tuple(range(3300, 3348, 2))
FIXED = "fixed_ring"
ADAPTIVE = "tactile_selected"
MIN_EXPOSURES = 6
MIN_MEAN_GAIN_DEG = .1
LOAD_CAP_N = .5
CONTACT_COLUMNS = (
    "selected_finger", "selected_finger_tactile_n", "selected_finger_contact_n",
    *(f"{digit}_tactile_peak_n" for digit in ACTUATORS),
    *(f"{digit}_recent_tactile_n" for digit in ACTUATORS),
)


class ContactYawController(YawAuthorityController):
    def __init__(self, *args, authority, choices, fixed_finger=None, **kwargs):
        super().__init__(*args, authority=authority, finger=fixed_finger, sign=1 if fixed_finger else 0, **kwargs)
        self.choices = choices
        self.recent_peaks = deque(maxlen=STABLE_SAMPLES)
        self.peaks_trace, self.median_trace, self.selected_trace = [], [], []
        self.selected = None

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        self.recent_peaks.append(peaks)
        self.peaks_trace.append(peaks)
        self.median_trace.append(np.median(self.recent_peaks, axis=0))
        return super().alarm_decision(gate, speed, tactile, peaks, yaw, position)

    def choose_finger(self):
        current = self.peaks_trace[-1]
        if np.count_nonzero(current >= SUPPORT_THRESHOLD_N) < MIN_SUPPORTING_FINGERS:
            return None
        median = self.median_trace[-1]
        recent = {digit: median[index] for index, digit in enumerate(ACTUATORS)
                  if digit in self.choices and self.candidate_supported(index, current[index], median[index])}
        if self.selected in recent:
            return self.selected
        return max(recent, key=lambda digit: min(recent[digit], LOAD_CAP_N) * self.choices[digit]["gain"], default=None)

    def candidate_supported(self, index, current, median):
        return current >= SUPPORT_THRESHOLD_N and median >= SUPPORT_THRESHOLD_N

    def __call__(self, tactile, action):
        action = super().__call__(tactile, action)
        self.selected = self.finger if self.auxiliary_trace[-1] else None
        if self.choices and self.post_ramp[-1] and self.excess_trace[-1] > TARGET_TOLERANCE_DEG:
            if len(self.selected_trace):
                self.selected = self.selected_trace[-1] or None
            self.selected = self.choose_finger()
            if self.selected is not None:
                strength = min(FINGER_GAIN * (self.excess_trace[-1] - TARGET_TOLERANCE_DEG), FINGER_LIMIT)
                adjustment = self.choices[self.selected]["sign"] * strength
                joint = self.actuators[self.selected]
                action[joint] = np.clip(action[joint] + adjustment, -1.0, 1.0)
                self.auxiliary_trace[-1] = adjustment
        self.selected_trace.append(self.selected or "")
        return action


def record(output, writer, seed, case, method, start, pulse, episode, *, extra_signals=None):
    run, agent, _ = episode
    indices = {digit: index for index, digit in enumerate(ACTUATORS)}
    contact_index = {digit: index for index, digit in enumerate(CONTACT_GROUPS)}
    peaks, medians = np.stack(agent.peaks_trace), np.stack(agent.median_trace)
    selected = agent.selected_trace
    estimated_load = np.full(STEPS + 1, np.nan)
    actual_load = np.full(STEPS + 1, np.nan)
    for frame, digit in enumerate(selected):
        if digit:
            estimated_load[frame] = peaks[frame, indices[digit]]
            actual_load[frame] = run.contact_forces[frame, contact_index[digit]]
            assert agent.post_ramp[frame] and abs(agent.auxiliary_trace[frame]) <= FINGER_LIMIT
    extras = dict(zip(CONTACT_COLUMNS, (
        np.array([*selected, ""]), estimated_load, actual_load,
        *(np.r_[peaks[:, index], np.nan] for index in indices.values()),
        *(np.r_[medians[:, index], np.nan] for index in indices.values()),
    )))
    if extra_signals:
        extras.update(extra_signals)
    row = record_trial(output, writer, seed, case, method, start, pulse, episode, extra_signals=extras)
    assert row["finger_assist_frames"] == sum(map(bool, selected))
    active = [digit for digit in selected if digit]
    row.update(
        selected_index_frames=active.count("ff"), selected_middle_frames=active.count("mf"),
        selected_ring_frames=active.count("rf"),
        switches_between_active_fingers=sum(a != b for a, b in zip(active, active[1:])),
        selected_real_support_frames=int(np.count_nonzero(actual_load >= SUPPORT_THRESHOLD_N)),
        selected_tactile_support_frames=int(np.count_nonzero(estimated_load >= SUPPORT_THRESHOLD_N)),
    )
    return row


def verify_archive(previous, method, episode):
    run, agent, _ = episode
    path = previous / "mu-1.35/traces" / f"3334-outward-{method}.npz"
    with np.load(path) as old:
        for name, actual in (("observation", run.states), ("executed_action", run.actions),
                             ("contact_force_n", run.contact_forces), ("alarm", agent.alarms),
                             ("auxiliary_finger_command", np.r_[agent.auxiliary_trace, np.nan])):
            np.testing.assert_array_equal(old[name], actual)


def run_coefficient(output, coefficient, *, common, initial_states, seeds, cases, treatments, previous=None):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, pairs, same_actions, replays, archival = [], 0, 0, 0, 0
    try:
        raw = env.unwrapped
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        groups = sensor_groups(raw)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)
        pulses, drive, threshold = common
        controllers = {name: partial(ContactYawController, threshold=threshold, authority=name, **config)
                       for name, config in treatments.items()}

        def execute(seed, case, name):
            return run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                               evaluation_start(seed), pulses[case], controller=controllers[name], reset_scene=reset_scene)

        if previous is not None and coefficient == 1.35:
            verify_archive(previous, "current", execute(3334, "outward", BASELINE))
            verify_archive(previous, "second_finger", execute(3334, "outward", FIXED))
            archival += 2
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS,
                                                    *AUTHORITY_COLUMNS, *CONTACT_COLUMNS])
            writer.writeheader()
            for index, seed in enumerate(seeds, start=1):
                start, control = evaluation_start(seed), {}
                for case in cases:
                    reference = execute(seed, case, BASELINE)
                    for name in treatments:
                        trial = reference if name == BASELINE else execute(seed, case, name)
                        run, agent, _ = trial
                        np.testing.assert_array_equal(run.states[0], initial_states.setdefault(seed, run.states[0].copy()))
                        if case == "control":
                            control[name] = run
                        elif control:
                            assert_shared_prefix(control[name], run, start)
                        if name != BASELINE:
                            same_actions += verify_pair(reference, trial)
                            pairs += 1
                        if previous is not None and index == 1 and case == "outward":
                            duplicate = execute(seed, case, name)
                            assert_replay(run, duplicate[0])
                            np.testing.assert_array_equal(agent.selected_trace, duplicate[1].selected_trace)
                            replays += 1
                        rows.append(record(output, writer, seed, case, name, start, pulses[case], trial))
                if index % 16 == 0:
                    print(f"{output.parent.name}/{output.name}: {index}/{len(seeds)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"trials": len(rows), "frames": len(rows) * (STEPS + 1), "verified_prefixes": pairs,
                  "identical_action_pairs": same_actions, "replays": replays, "archived_replays": archival}


def calibrate(rows):
    by_method = {}
    for row in rows:
        by_method.setdefault(row["method"], {})[key(row)] = row
    baseline = {pair: row for pair, row in by_method[BASELINE].items() if selected_cohort(row)}
    report, choices = {}, {}
    for digit in FINGERS:
        tested = {sign: by_method[f"probe-{digit}-{sign:+d}"] for sign in (-1, 1)}
        exposed = {sign: {pair for pair in baseline if trial[pair]["finger_assist_frames"] > 0}
                   for sign, trial in tested.items()}
        assert exposed[-1] == exposed[1]
        used = exposed[1]
        arms = {}
        for sign, table in tested.items():
            ordered = sorted(used)
            base_error = np.array([min(baseline[pair]["final_yaw_error_deg"], SELECTION_ERROR_CAP_DEG)
                                   for pair in ordered])
            trial_error = np.array([SELECTION_ERROR_CAP_DEG if table[pair]["dropped"] else
                                    min(table[pair]["final_yaw_error_deg"], SELECTION_ERROR_CAP_DEG) for pair in ordered])
            gain = float(np.mean(base_error - trial_error)) if ordered else None
            arms[str(sign)] = {"exposed_pairs": len(used), "mean_angular_gain_deg": gain,
                              "new_drops": sum(table[pair]["dropped"] for pair in used)}
        report[digit] = arms
        if len(used) < MIN_EXPOSURES:
            continue
        sign = max(arms, key=lambda value: (arms[value]["mean_angular_gain_deg"], -arms[value]["new_drops"]))
        gain = arms[sign]["mean_angular_gain_deg"]
        if gain >= MIN_MEAN_GAIN_DEG:
            choices[digit] = {"sign": int(sign), "gain": gain}
    return {"choices": choices, "reference_cohort": len(baseline), "candidate_responses": report}


def aggregate_selection(rows, methods):
    report = summarize(rows, methods)
    active_metrics = (
        "finger_assist_frames", "selected_index_frames", "selected_middle_frames", "selected_ring_frames",
        "switches_between_active_fingers", "selected_real_support_frames", "selected_tactile_support_frames",
    )
    for name in methods:
        candidates = [row for row in rows if row["method"] == name]
        groups = {"disturbed": [row for row in candidates if row["condition"] != "control"],
                  **{case: [row for row in candidates if row["condition"] == case] for case in CASES}}
        report.setdefault("selection_metrics", {})[name] = {
            label: {"active_trials": sum(row["finger_assist_frames"] > 0 for row in group),
                    "trials_with_switches": sum(row["switches_between_active_fingers"] > 0 for row in group),
                    **{metric: sum(row[metric] for row in group) for metric in active_metrics}}
            for label, group in groups.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/yaw-authority-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/contact-yaw-v1"))
    args = parser.parse_args()
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    used = {*prior["test_seeds"], *prior["selection_seeds"]}
    if used.intersection(SEEDS) or not set(DEVELOPMENT_SEEDS).issubset(prior["test_seeds"]):
        raise ValueError("Test requires fresh seeds and development uses the preceding block")
    if prior["finger_gain"] != FINGER_GAIN or prior["finger_limit"] != FINGER_LIMIT:
        raise ValueError("The fixed and tactile-selected arms must use the preceding correction magnitude")
    coefficients = prior["coefficients"]
    pulses = {case: Pulse(**prior["pulse_config"][case]) for case in CASES}
    common = pulses, Drive(**prior["drive"]), prior["detector_threshold_m_s"]
    started = time.monotonic()
    gym.register_envs(gymnasium_robotics)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "detector_threshold_m_s": prior["detector_threshold_m_s"],
        "shared_correction": prior["shared_correction"], "pulse_config": prior["pulse_config"], "drive": prior["drive"],
        "coefficients": coefficients, "selection_seeds": DEVELOPMENT_SEEDS, "test_seeds": SEEDS,
        "finger_gain": FINGER_GAIN, "finger_limit": FINGER_LIMIT, "minimum_exposures": MIN_EXPOSURES,
        "minimum_mean_gain_deg": MIN_MEAN_GAIN_DEG, "tactile_threshold_n": SUPPORT_THRESHOLD_N,
        "load_cap_n": LOAD_CAP_N, "tactile_history": STABLE_SAMPLES, "eligible_fingers": FINGERS,
        "selection_drop_cost_deg": SELECTION_ERROR_CAP_DEG,
    })

    candidates = {BASELINE: {"choices": {}}}
    for digit in FINGERS:
        for sign in (-1, 1):
            candidates[f"probe-{digit}-{sign:+d}"] = {"choices": {digit: {"sign": sign, "gain": 1.0}}}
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
    selection = calibrate(development)
    write_json(args.output / "frozen-finger-routes.json", {**selection, "audit": dev_audits})
    print(f"Frozen tactile finger routes: {selection['choices']}", flush=True)

    methods = {BASELINE: {"choices": {}}, FIXED: {"choices": {}, "fixed_finger": "rf"},
               ADAPTIVE: {"choices": selection["choices"]}}
    test, reports, initial_states = [], {}, {}
    for coefficient in coefficients:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, audit = run_coefficient(folder, coefficient, common=common, initial_states=initial_states, seeds=SEEDS,
                                      cases=CASES, treatments=methods, previous=args.previous)
        for row in rows:
            row["coefficient"] = label
        test.extend(rows)
        reports[label] = {**aggregate_selection(rows, methods), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": aggregate_selection(test, methods), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched contact-aware yaw study: {args.output}", flush=True)


if __name__ == "__main__":
    main()
