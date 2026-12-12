"""Measure pulse duration and verified companion support in angular correction."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from record_rollout import CONTACT_GROUPS, ENV_ID, SUPPORT_THRESHOLD_N, assert_replay, assert_shared_prefix
from run_closed_loop import FRAME_COLUMNS
from run_contact_yaw import CONTACT_COLUMNS, aggregate_selection
from run_geometry_support import GEOMETRY_COLUMNS, executor
from run_grasp_verification import FRAME_EXTRAS
from run_grip_comparison import FRAME_FIELDS
from run_loaded_finger_yaw import BURST, BURST_FRAMES, CALIBRATED, PROBE_COLUMNS, RESPONSE_FRAMES, LoadedFingerController, save_trial
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, write_rows
from run_recovery_lead import bootstrap_effect
from run_yaw_authority import AUTHORITY_COLUMNS, BASELINE, key, verify_pair
from tune_turning_a import evaluation_start, write_json


SEEDS = tuple(range(4100, 4148))
SHORT = "short"
GUARDED = "companion"
COMBINED = "short_companion"
SHORT_FRAMES = 2
METHODS = (BASELINE, CALIBRATED, SHORT, GUARDED, COMBINED)
DOSE_COLUMNS = ("verified_support_count", "companion_guard_blocks", "real_companion_count_while_steering")


class DoseController(LoadedFingerController):
    def __init__(self, *args, require_companion=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.require_companion = require_companion
        self.verified_support_trace, self.guard_trace = [], []

    def eligible_digits(self):
        candidates = super().eligible_digits()
        current, median = self.peaks_trace[-1], self.median_trace[-1]
        support = sum(self.candidate_supported(index, current[index], median[index]) for index in range(len(ACTUATORS)))
        blocks = bool(self.require_companion and support < 2 and candidates.intersection(self.routes))
        self.verified_support_trace.append(support)
        self.guard_trace.append(blocks)
        return set() if self.require_companion and support < 2 else candidates


def record(output, writer, seed, case, name, pulse, episode, approximation, margin, *, additional_signals=None):
    run, agent, _ = episode
    companion = np.full(len(run.time), np.nan)
    group = {digit: index for index, digit in enumerate(CONTACT_GROUPS)}
    for frame, digit in enumerate(agent.selected_trace):
        if digit:
            supported = run.contact_forces[frame, :len(ACTUATORS)] >= SUPPORT_THRESHOLD_N
            companion[frame] = np.count_nonzero(supported) - int(supported[group[digit]])
            if agent.require_companion:
                assert agent.verified_support_trace[frame] >= 2
    signals = {
        "verified_support_count": np.r_[agent.verified_support_trace, np.nan],
        "companion_guard_blocks": np.r_[agent.guard_trace, False],
        "real_companion_count_while_steering": companion,
    }
    if additional_signals:
        signals.update(additional_signals)
    row = save_trial(output, writer, seed, case, name, pulse, episode, approximation, margin, additional_signals=signals)
    row.update(
        maximum_angular_pulse_frames=agent.burst_frames, companion_guard=agent.require_companion,
        companion_guard_frames=sum(agent.guard_trace),
        steering_frames_with_real_companion=int(np.count_nonzero(companion >= 1)),
    )
    return row


def verify_archive(previous, method, episode):
    path = previous / "mu-1.00/traces" / f"3962-outward-{method}.npz"
    run, agent, _ = episode
    with np.load(path) as old:
        for name, actual in (("observation", run.states), ("executed_action", run.actions), ("alarm", agent.alarms),
                             ("selected_finger", np.array([*agent.selected_trace, ""])),
                             ("auxiliary_finger_command", np.r_[agent.auxiliary_trace, np.nan])):
            np.testing.assert_array_equal(old[name], actual)


def verify_against_standard(standard, trial):
    old, _, _ = standard
    new, _, _ = trial
    changed = np.flatnonzero(np.any(old.actions != new.actions, axis=1))
    first = int(changed[0]) if changed.size else len(old.actions)
    assert_shared_prefix(old, new, first)
    np.testing.assert_array_equal(old.applied_force, new.applied_force)
    return int(changed.size == 0)


def run_level(output, coefficient, *, common, initial_states, previous):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    protocol, pulses, drive, approximation, margin, routes = common
    settings = {
        BASELINE: {"routes": {}},
        CALIBRATED: {"routes": routes},
        SHORT: {"routes": routes, "burst_frames": SHORT_FRAMES},
        GUARDED: {"routes": routes, "require_companion": True},
        COMBINED: {"routes": routes, "burst_frames": SHORT_FRAMES, "require_companion": True},
    }
    rows, repeats, prefixes, standard_prefixes, identical, archival = [], 0, 0, 0, 0, 0
    try:
        execute = executor(env, coefficient, pulses, drive, protocol["detector_threshold_m_s"], controller_type=DoseController)

        def run(seed, case, name):
            return execute(seed, case, authority=name, approximations=(approximation,), margin=margin, **settings[name])

        if coefficient == 1.:
            for name in (BASELINE, CALIBRATED):
                verify_archive(previous, name, run(3962, "outward", name))
                archival += 1
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            fields = (*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS,
                      *AUTHORITY_COLUMNS, *CONTACT_COLUMNS, *GEOMETRY_COLUMNS, *PROBE_COLUMNS, *DOSE_COLUMNS)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for index, seed in enumerate(SEEDS, start=1):
                controls = {}
                for case in CASES:
                    start = evaluation_start(seed)
                    trials = {name: run(seed, case, name) for name in METHODS}
                    for name, trial in trials.items():
                        trajectory, agent, _ = trial
                        np.testing.assert_array_equal(trajectory.states[0],
                                                      initial_states.setdefault(seed, trajectory.states[0].copy()))
                        if case == "control":
                            controls[name] = trajectory
                        else:
                            assert_shared_prefix(controls[name], trajectory, start)
                        if name != BASELINE:
                            verify_pair(trials[BASELINE], trial)
                            prefixes += 1
                        if name in (SHORT, GUARDED, COMBINED):
                            identical += verify_against_standard(trials[CALIBRATED], trial)
                            standard_prefixes += 1
                        if index == 1 and case == "outward":
                            duplicate = run(seed, case, name)
                            assert_replay(trajectory, duplicate[0])
                            np.testing.assert_array_equal(agent.guard_trace, duplicate[1].guard_trace)
                            repeats += 1
                        rows.append(record(output, writer, seed, case, name, pulses[case], trial, approximation, margin))
                if index % 12 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"trials": len(rows), "frames": len(rows) * (STEPS + 1), "verified_prefixes": prefixes,
                  "prefixes_vs_calibrated": standard_prefixes, "identical_to_calibrated": identical,
                  "replays": repeats, "archived_replays": archival}


METRICS = ("losses_after_pulse", "low_support_frames", "final_yaw_error_deg", "dropped",
           "recovery_and_goal", "recovered_by_deadline")
DOSE_METRICS = ("angular_pulses_started", "angular_pulses_aborted", "companion_guard_frames",
                "steering_frames_with_real_companion", "finger_assist_frames")


def summarize(rows):
    results = aggregate_selection(rows, METHODS)
    tables = {name: {key(row): row for row in rows if row["method"] == name} for name in METHODS}
    contrasts = ((SHORT, CALIBRATED), (GUARDED, CALIBRATED), (COMBINED, CALIBRATED),
                 (COMBINED, SHORT), (COMBINED, GUARDED), (CALIBRATED, BASELINE))
    for candidate, reference in contrasts:
        all_pairs = [(row, tables[reference][scenario]) for scenario, row in tables[candidate].items()]
        scopes = {case: [pair for pair in all_pairs if pair[0]["condition"] in
                         (CASES[1:] if case == "disturbed" else (case,))]
                  for case in ("disturbed", *CASES)}
        results.setdefault("dose_comparisons", {})[f"{candidate}_minus_{reference}"] = {
            case: {measure: bootstrap_effect(group, measure) for measure in METRICS}
            for case, group in scopes.items()
        }
    for method, table in tables.items():
        results.setdefault("dose_outcomes", {})[method] = {}
        for case in ("disturbed", *CASES):
            selected = [row for row in table.values() if row["condition"] in (CASES[1:] if case == "disturbed" else (case,))]
            results["dose_outcomes"][method][case] = {
                name: sum(row[name] for row in selected) for name in (*DOSE_METRICS, "low_support_frames")
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/loaded-finger-yaw-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/yaw-dose-v1"))
    args = parser.parse_args()
    protocol = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.previous / "calibration-before-test.json").read_text(encoding="utf-8"))
    if set(SEEDS).intersection((*protocol["test_seeds"], *protocol["development_seeds"])):
        raise ValueError("Dose comparison requires new seeds")
    if (protocol["burst_normalized"], protocol["burst_frames"], protocol["response_frames"]) != (
        BURST, BURST_FRAMES, RESPONSE_FRAMES
    ):
        raise ValueError("Dose comparison requires the archived reference settings")
    pulses = {case: Pulse(**protocol["pulse_config"][case]) for case in CASES}
    drive = Drive(**protocol["drive"])
    fit = protocol["filter"]
    common = protocol, pulses, drive, fit["approximation"], fit["margin_mm"] / 1000, frozen["routes"]

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "detector_threshold_m_s": protocol["detector_threshold_m_s"],
        "shared_correction": protocol["shared_correction"], "pulse_config": protocol["pulse_config"],
        "drive": protocol["drive"], "coefficients": protocol["coefficients"], "filter": fit, "routes": frozen["routes"],
        "test_seeds": SEEDS, "arms": METHODS, "burst_normalized": BURST, "standard_burst_frames": BURST_FRAMES,
        "short_burst_frames": SHORT_FRAMES, "minimum_frames_between_starts": RESPONSE_FRAMES,
        "companion_support": "at least one other finger with current and recent tactile load and cube proximity",
    })
    gym.register_envs(gymnasium_robotics)
    started = time.monotonic()
    episodes, reports, initial_states = [], {}, {}
    for coefficient in protocol["coefficients"]:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, audit = run_level(folder, coefficient, common=common, initial_states=initial_states, previous=args.previous)
        for row in rows:
            row["coefficient"] = label
        episodes.extend(rows)
        reports[label] = {**summarize(rows), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": summarize(episodes), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched dose and companion-support comparison: {args.output}", flush=True)


if __name__ == "__main__":
    main()
