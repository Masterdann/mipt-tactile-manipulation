"""Compare a dose-matched, tactile-directed grip boost at the start of the pause."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from record_rollout import (
    ENV_ID, MIN_SUPPORTING_FINGERS, SUPPORT_THRESHOLD_N, assert_replay, assert_shared_prefix, support_events,
)
from run_closed_loop import FRAME_COLUMNS, RECOVERY_STEPS
from run_contact_yaw import CONTACT_COLUMNS
from run_geometry_support import GEOMETRY_COLUMNS, executor
from run_grasp_verification import FRAME_EXTRAS
from run_grip_comparison import BURST_STEPS, FRAME_FIELDS, LIGHT_GRIP
from run_loaded_finger_yaw import PROBE_COLUMNS
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, write_rows
from run_recovery_lead import bootstrap_effect
from run_yaw_authority import AUTHORITY_COLUMNS, key
from run_yaw_dose import DOSE_COLUMNS, GUARDED, DoseController, record
from tune_turning_a import evaluation_start, write_json


SEEDS = tuple(range(4300, 4364))
GEOMETRY_SEEDS = tuple(range(4400, 4448))
REPLICATION_SEED_START = 4600
REPLICATION_CASES = ("upward", "outward")
CURRENT, FIXED, DIRECTED = "current_regrasp", "fixed_boost", "directed_boost"
METHODS = (CURRENT, FIXED, DIRECTED)
LOOKBACK_FRAMES = 3
MIN_HISTORY_CONTACTS = 2
MIN_UNLOAD_N = .05
MIN_UNLOAD_FRACTION = .25
DIGITS = tuple(ACTUATORS)
BOOST_COLUMNS = ("pause_boost_digit", "pause_boost_normalized", "pause_boost_applied", "pause_boost_selected_by_touch")
METRICS = ("dropped", "low_support_frames_after_alarm", "lost_after_alarm_window", "losses_after_pulse",
           "low_support_frames", "recovered_by_deadline", "recovery_and_goal", "final_yaw_error_deg")


class BoostController(DoseController):
    def __init__(self, *args, boost_method, geometry_assisted=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.boost_method = boost_method
        self.geometry_assisted = geometry_assisted
        self.boost_digit = None
        self.tactile_target = None
        self.geometry_target = None
        self.target_load_history = self.target_load_at_alarm = None
        self.boost_trace = []

    def select_tactile_target(self):
        approximation = self.approximations[0]
        previous_measurements = np.asarray(self.distances[approximation][-LOOKBACK_FRAMES - 1:-1])
        previous_loads = np.asarray(self.peaks_trace[-LOOKBACK_FRAMES - 1:-1])
        recent = np.median(previous_loads, axis=0)
        current = self.peaks_trace[-1]
        unloaded = recent - current
        supported = np.count_nonzero(previous_measurements[:, 1, :] <= self.margin, axis=0)
        near = self.distances[approximation][-1][0] <= self.margin
        eligible = ((supported >= MIN_HISTORY_CONTACTS) & near & (recent >= SUPPORT_THRESHOLD_N)
                    & (unloaded >= MIN_UNLOAD_N) & (unloaded >= MIN_UNLOAD_FRACTION * recent))
        eligible[DIGITS.index(self.drive.digit)] = False
        if np.any(eligible):
            target = int(np.argmax(np.where(eligible, unloaded, -np.inf)))
            self.target_load_history, self.target_load_at_alarm = float(recent[target]), float(current[target])
            return DIGITS[target]
        return None

    def nearest_finger(self):
        distances = self.distances[self.approximations[0]][-1][0].copy()
        distances[DIGITS.index(self.drive.digit)] = np.inf
        nearest = int(np.argmin(distances))
        return DIGITS[nearest] if distances[nearest] <= self.margin else None

    def __call__(self, tactile, action):
        frame = len(self.modes)
        action = super().__call__(tactile, action)
        if self.alarms[-1]:
            self.tactile_target = self.select_tactile_target()
            if self.geometry_assisted and self.tactile_target is None:
                self.geometry_target = self.nearest_finger()
            if self.boost_method == FIXED:
                self.boost_digit = self.grip_digits[1]
            elif self.boost_method == DIRECTED:
                self.boost_digit = self.tactile_target or self.geometry_target or self.grip_digits[1]
        digit, command, applied = "", 0., 0.
        if self.boost_digit and self.burst_trace[-1]:
            assert self.modes[-1] == "regrasp" and self.scales[-1] == 0.
            assert self.pause_frame <= frame < self.pause_frame + BURST_STEPS
            digit, command = self.boost_digit, LIGHT_GRIP
            joint = self.actuators[digit]
            before = float(action[joint])
            action[joint] = np.clip(before + command, -1., 1.)
            applied = float(action[joint]) - before
        self.boost_trace.append((digit, command, applied))
        return action


def record_trial(output, writer, seed, case, method, pulse, episode, approximation, margin):
    run, agent, _ = episode
    digits, command, applied = zip(*agent.boost_trace)
    tactile_selected = agent.boost_method == DIRECTED and agent.tactile_target is not None
    extras = dict(zip(BOOST_COLUMNS, (np.array([*digits, ""]), np.r_[command, np.nan], np.r_[applied, np.nan],
                                      np.r_[(np.asarray(command) > 0) & tactile_selected, False])))
    row = record(output, writer, seed, case, method, pulse, episode, approximation, margin, additional_signals=extras)
    support, losses = support_events(run.contact_forces)
    alarm, drop = agent.pause_frame, row["first_drop_frame"]
    after_alarm = slice(alarm + 1, alarm + RECOVERY_STEPS + 1) if alarm is not None else slice(0, 0)
    weak = support[after_alarm] < MIN_SUPPORTING_FINGERS
    if agent.geometry_assisted:
        row["geometry_target"] = agent.geometry_target
    row.update(
        pause_boost_digit=agent.boost_digit, tactile_target=agent.tactile_target,
        tactile_target_recent_n=agent.target_load_history, tactile_target_alarm_n=agent.target_load_at_alarm,
        pause_boost_frames=int(np.count_nonzero(command)), pause_boost_applied_total=float(np.sum(applied)),
        alarm_window_observed=alarm is not None and alarm + RECOVERY_STEPS < len(run.time),
        low_support_frames_after_alarm=int(weak.sum()), lost_after_alarm_window=bool(losses[after_alarm].any()),
        drop_frames_after_alarm=drop - alarm if alarm is not None and drop is not None else None,
    )
    return row


def verify_pair(current, alternative):
    reference, reference_agent, _ = current
    trial, agent, _ = alternative
    pause = reference_agent.pause_frame
    assert pause == agent.pause_frame and reference_agent.tactile_target == agent.tactile_target
    assert reference_agent.geometry_target == agent.geometry_target
    np.testing.assert_array_equal(reference_agent.alarms, agent.alarms)
    np.testing.assert_array_equal(reference.applied_force, trial.applied_force)
    cutoff = pause if pause is not None else len(reference.actions)
    np.testing.assert_array_equal(reference.actions[:cutoff], trial.actions[:cutoff])
    np.testing.assert_array_equal(reference.states[:cutoff + 1], trial.states[:cutoff + 1])
    if pause is None:
        assert_replay(reference, trial)
        assert not any(digit for digit, _, _ in agent.boost_trace)
        return
    np.testing.assert_array_equal(reference_agent.scores[:pause + 1], agent.scores[:pause + 1])
    expected = reference.actions[pause].copy()
    target = agent.actuators[agent.boost_digit]
    expected[target] = np.clip(float(expected[target]) + LIGHT_GRIP, -1., 1.)
    np.testing.assert_array_equal(expected, trial.actions[pause])
    assert tuple(frame for frame, (_, command, _) in enumerate(agent.boost_trace) if command) == tuple(
        range(pause, min(STEPS, pause + BURST_STEPS))
    )


def verify_archive(source, episode):
    run, agent, _ = episode
    path = source / "mu-0.65/traces/4132-outward-companion.npz"
    with np.load(path) as old:
        for name, actual in (("observation", run.states), ("executed_action", run.actions), ("alarm", agent.alarms),
                             ("contact_force_n", run.contact_forces), ("ramp_index", np.r_[agent.progress_trace, -1])):
            np.testing.assert_array_equal(old[name], actual)


def run_level(output, coefficient, *, common, seeds, initial_states, previous, geometry_assisted, cases=CASES,
              replication_source=None):
    output.mkdir()
    (output / "traces").mkdir()
    protocol, pulses, drive, approximation, margin = common
    env = gym.make(ENV_ID)
    rows, prefixes, replays, archival, matched_boosts = [], 0, 0, 0, 0
    try:
        executor_for_level = executor(env, coefficient, pulses, drive, protocol["detector_threshold_m_s"],
                                      controller_type=BoostController)

        def run(seed, case, name):
            # Keep the post-ramp authority and both of its support checks identical.
            return executor_for_level(seed, case, authority=GUARDED, approximations=(approximation,), margin=margin,
                                      routes=protocol["routes"], require_companion=True, boost_method=name,
                                      geometry_assisted=geometry_assisted)

        if coefficient == .65:
            verify_archive(previous, run(4132, "outward", CURRENT))
            archival += 1
            if replication_source is not None:
                for name in METHODS:
                    run_data, agent, _ = run(4431, "outward", name)
                    with np.load(replication_source / f"mu-0.65/traces/4431-outward-{name}.npz") as old:
                        for field, measured in (("observation", run_data.states), ("executed_action", run_data.actions),
                                                ("contact_force_n", run_data.contact_forces), ("alarm", agent.alarms)):
                            np.testing.assert_array_equal(old[field], measured)
                    archival += 1
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            fields = (*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS, *AUTHORITY_COLUMNS,
                      *CONTACT_COLUMNS, *GEOMETRY_COLUMNS, *PROBE_COLUMNS, *DOSE_COLUMNS, *BOOST_COLUMNS)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for index, seed in enumerate(seeds, start=1):
                controls = {}
                for case in dict.fromkeys(("control", *cases)):
                    trials = {name: run(seed, case, name) for name in METHODS}
                    fixed, directed = trials[FIXED], trials[DIRECTED]
                    if fixed[1].boost_digit == directed[1].boost_digit:
                        assert_replay(fixed[0], directed[0])
                        matched_boosts += case in cases
                    for name, trial in trials.items():
                        trajectory, agent, _ = trial
                        np.testing.assert_array_equal(trajectory.states[0],
                                                      initial_states.setdefault(seed, trajectory.states[0].copy()))
                        if case == "control":
                            controls[name] = trajectory
                            if case not in cases:
                                continue
                        else:
                            assert_shared_prefix(controls[name], trajectory, evaluation_start(seed))
                        if name != CURRENT:
                            verify_pair(trials[CURRENT], trial)
                            prefixes += 1
                        if index == 1 and case in ("outward", "upward"):
                            duplicate = run(seed, case, name)
                            assert_replay(trajectory, duplicate[0])
                            np.testing.assert_array_equal(agent.boost_trace, duplicate[1].boost_trace)
                            replays += 1
                        row = record_trial(output, writer, seed, case, name, pulses[case], trial, approximation, margin)
                        rows.append({**row, "coefficient": f"{coefficient:.2f}"})
                if index % 16 == 0:
                    print(f"{output.name}: {index}/{len(seeds)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"trials": len(rows), "frames": len(rows) * (STEPS + 1), "verified_prefixes": prefixes,
                  "identical_doses_and_digits": matched_boosts, "replays": replays, "archived_replays": archival}


def summarize(rows):
    report = {}
    observed_cases = {row["condition"] for row in rows}
    for scope in ("disturbed", *(case for case in CASES if case in observed_cases)):
        cases = observed_cases - {"control"} if scope == "disturbed" else (scope,)
        tables = {name: {key(row): row for row in rows if row["condition"] in cases and row["method"] == name}
                  for name in METHODS}
        outcomes = {}
        for name, table in tables.items():
            selected = list(table.values())
            observed = [row for row in selected if row["alarm_window_observed"]]
            outcomes[name] = {
                "episodes": len(selected), "alarms": sum(row["first_alarm_frame"] is not None for row in selected),
                "complete_alarm_windows": len(observed), "dropped": sum(row["dropped"] for row in selected),
                "recovered_by_deadline": sum(row["recovered_by_deadline"] for row in selected),
                "recovery_and_goal": sum(row["recovery_and_goal"] for row in selected),
                "mean_final_yaw_error_deg": float(np.mean([row["final_yaw_error_deg"] for row in selected])),
                "ramp_completed": sum(row["ramp_completion_frame"] is not None for row in selected),
                "dropped_without_completing_ramp": sum(row["dropped"] and row["ramp_completion_frame"] is None for row in selected),
                "resumed_after_confirmed_drop": sum(row["resume_after_confirmed_drop"] for row in selected),
                "losses_after_pulse": sum(row["losses_after_pulse"] for row in selected),
                "low_support_frames_after_alarm": sum(row["low_support_frames_after_alarm"] for row in observed),
                "boosts": sum(row["pause_boost_digit"] is not None for row in selected),
                "boost_digit_counts": {digit: sum(row["pause_boost_digit"] == digit for row in selected) for digit in DIGITS},
                "tactile_targets": sum(row["tactile_target"] is not None for row in selected),
            }
            if selected and "geometry_target" in selected[0]:
                outcomes[name]["geometry_targets"] = sum(row["geometry_target"] is not None for row in selected)
        contrasts = {}
        for method, baseline in ((DIRECTED, CURRENT), (FIXED, CURRENT), (DIRECTED, FIXED)):
            pairs = [(row, tables[baseline][trial_key]) for trial_key, row in tables[method].items()]
            complete = [pair for pair in pairs if pair[0]["alarm_window_observed"] and pair[1]["alarm_window_observed"]]
            contrasts[f"{method}_minus_{baseline}"] = {
                "drops_avoided": sum(base["dropped"] and not trial["dropped"] for trial, base in pairs),
                "new_drops": sum(trial["dropped"] and not base["dropped"] for trial, base in pairs),
                "changed_boost_digit_when_both_boost": sum(bool(trial["pause_boost_digit"] and base["pause_boost_digit"]
                    and trial["pause_boost_digit"] != base["pause_boost_digit"]) for trial, base in pairs),
                "effects": {metric: bootstrap_effect(complete if metric in ("low_support_frames_after_alarm",
                    "lost_after_alarm_window") else pairs, metric) for metric in METRICS},
            }
        report[scope] = {"outcomes": outcomes, "contrasts": contrasts}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--geometry-assisted", action="store_true", help="Use nearest finger if no tactile target qualifies")
    parser.add_argument("--replicate", type=Path, metavar="EXPLORATORY_RUN", help="Replicate the frozen geometry-assisted run")
    parser.add_argument("--replication-seeds", type=int, default=96)
    args = parser.parse_args()
    cases = CASES
    if args.replicate is not None:
        args.geometry_assisted = True
        cases = REPLICATION_CASES
        if args.replication_seeds < 2 or args.output is None:
            parser.error("Replication requires an explicit --output and at least two seeds")
        seeds = tuple(range(REPLICATION_SEED_START, REPLICATION_SEED_START + args.replication_seeds))
    else:
        seeds = GEOMETRY_SEEDS if args.geometry_assisted else SEEDS
    output = args.output or Path("runs/pause-boost-geometry-v1" if args.geometry_assisted else "runs/pause-boost-v1")
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if set(seeds) & set(prior["test_seeds"]) or GUARDED not in prior["arms"]:
        raise ValueError("The study needs new seeds and the archived guarded-ramp reference")
    if (prior["shared_correction"]["brief_steps"], prior["shared_correction"]["light_grip"]) != (BURST_STEPS, LIGHT_GRIP):
        raise ValueError("The boost must match the frozen dose and pause timing")
    pulses = {case: Pulse(**prior["pulse_config"][case]) for case in CASES}
    approximation, margin = prior["filter"]["approximation"], prior["filter"]["margin_mm"] / 1000
    common = prior, pulses, Drive(**prior["drive"]), approximation, margin
    shared = {field: prior[field] for field in ("environment", "detector_threshold_m_s", "shared_correction", "drive",
                                               "pulse_config", "coefficients", "filter", "routes")}
    protocol = {
        **shared, "previous": str(args.previous), "reference_arm": GUARDED, "test_seeds": seeds, "arms": METHODS,
        "boost_normalized": LIGHT_GRIP, "boost_frames_from_alarm": BURST_STEPS, "lookback_frames": LOOKBACK_FRAMES,
        "min_frames_with_verified_prior_contact": MIN_HISTORY_CONTACTS, "min_unload_n": MIN_UNLOAD_N,
        "min_unload_fraction": MIN_UNLOAD_FRACTION, "weak_grip_window_after_alarm_frames": RECOVERY_STEPS,
        "target_tiebreak_order": DIGITS, "post_ramp_burst_frames": prior["standard_burst_frames"],
        "target_fallback": "nearest eligible tactile site within filter margin, then opposing finger"
        if args.geometry_assisted else "opposing finger",
    }
    if args.replicate is not None:
        frozen = json.loads((args.replicate / "protocol.json").read_text(encoding="utf-8"))
        if set(seeds) & set(frozen["test_seeds"]):
            raise ValueError("Replication seeds must be distinct from exploration seeds")
        for field in protocol.keys() - {"test_seeds", "previous"}:
            if json.loads(json.dumps(protocol[field])) != frozen[field]:
                raise ValueError(f"Replication changed frozen field: {field}")
        protocol["exploratory_run"] = str(args.replicate)
        protocol["cases"] = cases
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    gym.register_envs(gymnasium_robotics)
    started = time.monotonic()
    all_rows, by_coefficient, initial_states = [], {}, {}
    for coefficient in prior["coefficients"]:
        label = f"{coefficient:.2f}"
        level = output / f"mu-{label}"
        rows, audit = run_level(level, coefficient, common=common, seeds=seeds, initial_states=initial_states,
                                previous=args.previous, geometry_assisted=args.geometry_assisted, cases=cases,
                                replication_source=args.replicate)
        all_rows.extend(rows)
        by_coefficient[label] = {"results": summarize(rows), "audit": audit}
        write_json(level / "summary.json", by_coefficient[label])
    write_json(output / "summary.json", {"overall": summarize(all_rows), "by_coefficient": by_coefficient,
                                         "elapsed_seconds": time.monotonic() - started})
    print(f"Completed matched pause boost comparison: {output}", flush=True)


if __name__ == "__main__":
    main()
