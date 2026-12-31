"""Calibrate short angular corrections on fingers with verified support."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from record_rollout import CONTACT_GROUPS, ENV_ID, MIN_SUPPORTING_FINGERS, SUPPORT_THRESHOLD_N, assert_replay, assert_shared_prefix
from run_closed_loop import FRAME_COLUMNS, TARGET_TOLERANCE_DEG
from run_contact_yaw import CONTACT_COLUMNS, LOAD_CAP_N, aggregate_selection
from run_geometry_support import GEOMETRY_COLUMNS, GeometryYawController, executor, store_trial
from run_grasp_verification import FRAME_EXTRAS, confirmed_drop_frames
from run_grip_comparison import FRAME_FIELDS
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, write_rows
from run_yaw_authority import AUTHORITY_COLUMNS, BASELINE, signed_excess, verify_pair
from tune_turning_a import evaluation_start, write_json


SEEDS = tuple(range(3900, 3964))
DEVELOPMENT_SEEDS = tuple(range(3700, 3748, 2))
DIGITS = ("ff", "mf", "th")
ASSAY = "calibration_pulse"
CALIBRATED = "contact_calibrated"
BURST = .12
BURST_FRAMES = 4
RESPONSE_FRAMES = 6
OPPORTUNITY_SEPARATION = 12
MIN_DISTINCT_PAIRS = 8
MIN_GAIN_DEG = .1
MAX_SUPPORT_LOSS = .12
PROBE_COLUMNS = (
    "angular_pulse_started", "angular_pulse_aborted", "angular_pulse_request",
    *(f"{digit}_angular_eligible" for digit in DIGITS),
)
INDEX = {digit: index for index, digit in enumerate(ACTUATORS)}


class LoadedFingerController(GeometryYawController):
    def __init__(self, *args, routes, plan=None, burst_frames=BURST_FRAMES, **kwargs):
        super().__init__(*args, choices={}, **kwargs)
        self.routes, self.plan = routes, plan
        self.burst_frames = burst_frames
        self.eligible_trace, self.started_trace, self.aborted_trace, self.request_trace = [], [], [], []
        self.pending = None
        self.next_start = 0

    def eligible_digits(self):
        if not self.post_ramp[-1] or self.excess_trace[-1] <= TARGET_TOLERANCE_DEG:
            return set()
        current, median = self.peaks_trace[-1], self.median_trace[-1]
        if np.count_nonzero(current >= SUPPORT_THRESHOLD_N) < MIN_SUPPORTING_FINGERS:
            return set()
        return {digit for digit in DIGITS
                if self.candidate_supported(INDEX[digit], current[INDEX[digit]], median[INDEX[digit]])}

    def choose_burst(self, frame, eligible):
        if self.plan is not None:
            start, digit, sign = self.plan
            if start == frame:
                if digit not in eligible:
                    raise RuntimeError("The scheduled probe must start on its matched eligible frame")
                return digit, sign
        if frame < self.next_start or frame + RESPONSE_FRAMES > STEPS:
            return None
        recent = self.median_trace[-1]
        choices = {digit: min(recent[INDEX[digit]], LOAD_CAP_N) * route["gain"]
                   for digit, route in self.routes.items() if digit in eligible}
        if not choices:
            return None
        digit = max(choices, key=choices.get)
        return digit, self.routes[digit]["sign"]

    def __call__(self, tactile, action):
        frame = len(self.modes)
        action = super().__call__(tactile, action)
        eligible = self.eligible_digits()
        self.eligible_trace.append(tuple(digit in eligible for digit in DIGITS))
        started = aborted = False
        if self.pending is not None and frame - self.pending[2] >= self.burst_frames:
            self.pending = None
        if self.pending is not None and self.pending[0] not in eligible:
            self.pending = None
            aborted = True
        if self.pending is None:
            chosen = self.choose_burst(frame, eligible)
            if chosen is not None:
                self.pending = (*chosen, frame)
                self.next_start = frame + RESPONSE_FRAMES
                started = True
        request = ""
        if self.pending is not None:
            digit, sign, _ = self.pending
            joint = self.actuators[digit]
            action[joint] = np.clip(action[joint] + sign * BURST, -1.0, 1.0)
            self.selected_trace[-1] = digit
            self.auxiliary_trace[-1] = sign * BURST
            request = digit
        self.started_trace.append(started)
        self.aborted_trace.append(aborted)
        self.request_trace.append(request)
        return action


def extra_signals(agent):
    flags = np.asarray(agent.eligible_trace, dtype=bool)
    return dict(zip(PROBE_COLUMNS, (
        np.r_[agent.started_trace, False], np.r_[agent.aborted_trace, False],
        np.array([*agent.request_trace, ""]),
        *(np.r_[flags[:, index], False] for index in range(len(DIGITS))),
    )))


def archive_reference(previous, folder, seed, case, episode):
    with (previous / folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        row = next(row for row in csv.DictReader(file) if int(row["seed"]) == seed
                   and row["condition"] == case and row["method"] == BASELINE)
    run, agent, _ = episode
    with np.load(previous / folder / row["trace"]) as archived:
        np.testing.assert_array_equal(run.states, archived["observation"])
        np.testing.assert_array_equal(run.actions, archived["executed_action"])
        np.testing.assert_array_equal(agent.alarms, archived["alarm"])


def save_trial(output, writer, seed, case, name, pulse, episode, approximation, margin, *, additional_signals=None):
    agent = episode[1]
    signals = extra_signals(agent)
    if additional_signals:
        signals.update(additional_signals)
    row = store_trial(output, writer, seed, case, name, evaluation_start(seed), pulse, episode,
                      approximation, margin, extra_signals=signals)
    row.update(angular_pulses_started=sum(agent.started_trace), angular_pulses_aborted=sum(agent.aborted_trace),
               planned_frame=agent.plan[0] if agent.plan else None,
               planned_finger=agent.plan[1] if agent.plan else None,
               planned_sign=agent.plan[2] if agent.plan else None)
    if name == BASELINE:
        assert row["finger_assist_frames"] == 0
    return row


def opportunities(agent):
    mask = np.array(agent.eligible_trace)
    for index, digit in enumerate(DIGITS):
        times = np.flatnonzero(mask[:STEPS - RESPONSE_FRAMES + 1, index])
        if times.size:
            yield digit, int(times[0])
            later = times[times >= times[0] + OPPORTUNITY_SEPARATION]
            if later.size:
                yield digit, int(later[0])


def probe_measurement(reference, other, *, coefficient, seed, digit, sign, start):
    nominal, _, nominal_yaw = reference
    trial, agent, trial_yaw = other
    end = start + RESPONSE_FRAMES
    assert tuple(np.flatnonzero(agent.started_trace)) == (start,)
    assert_shared_prefix(nominal, trial, start)
    np.testing.assert_array_equal(nominal.actions[:start], trial.actions[:start])
    np.testing.assert_array_equal(nominal.applied_force, trial.applied_force)
    nominal_support = np.count_nonzero(nominal.contact_forces[:, :len(ACTUATORS)] >= SUPPORT_THRESHOLD_N, axis=1)
    measured_support = np.count_nonzero(trial.contact_forces[:, :len(ACTUATORS)] >= SUPPORT_THRESHOLD_N, axis=1)
    baseline_drop, measured_drop = confirmed_drop_frames(nominal)[end], confirmed_drop_frames(trial)[end]
    reference_error = abs(signed_excess(nominal_yaw[end]))
    final_error = abs(signed_excess(trial_yaw[end]))
    reference_contact = float(nominal.contact_forces[start, tuple(CONTACT_GROUPS).index(digit)])
    local = slice(start + 1, end + 1)
    return {
        "coefficient": coefficient, "seed": seed, "finger": digit, "sign": sign, "start_frame": start, "response_frame": end,
        "true_support_at_start": reference_contact >= SUPPORT_THRESHOLD_N, "start_force_n": reference_contact,
        "baseline_error_deg": reference_error, "probe_error_deg": final_error,
        "gain_deg": reference_error - final_error,
        "signed_yaw_change_vs_reference_deg": float((trial_yaw[end] - nominal_yaw[end] + 180.) % 360. - 180.),
        "increase_in_low_support_fraction": float(np.mean(measured_support[local] < MIN_SUPPORTING_FINGERS) -
                                                   np.mean(nominal_support[local] < MIN_SUPPORTING_FINGERS)),
        "new_drop": bool(measured_drop and not baseline_drop), "applied_frames": sum(bool(digit) for digit in agent.selected_trace),
        "aborted": any(agent.aborted_trace),
    }


def output_writer(file):
    fields = (*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS,
              *AUTHORITY_COLUMNS, *CONTACT_COLUMNS, *GEOMETRY_COLUMNS, *PROBE_COLUMNS)
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    return writer


def prepare(folder):
    folder.mkdir()
    (folder / "traces").mkdir()


def development(output, previous, protocol, pulses, drive, approximation, margin):
    (output / "development").mkdir()
    measures, audit = [], {}
    for coefficient in protocol["coefficients"]:
        tag = f"mu-{coefficient:.2f}"
        folder = output / "development" / tag
        prepare(folder)
        env = gym.make(ENV_ID)
        rows = []
        try:
            run = executor(env, coefficient, pulses, drive, protocol["detector_threshold_m_s"],
                           controller_type=LoadedFingerController)
            options = {"routes": {}, "approximations": (approximation,), "margin": margin}
            with gzip.open(folder / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
                writer = output_writer(file)
                for index, seed in enumerate(DEVELOPMENT_SEEDS, start=1):
                    reference = run(seed, "outward", authority=BASELINE, **options)
                    if index == 1:
                        archive_reference(previous, tag, seed, "outward", reference)
                    rows.append(save_trial(folder, writer, seed, "outward", BASELINE, pulses["outward"],
                                           reference, approximation, margin))
                    for digit, start in opportunities(reference[1]):
                        for sign in (-1, 1):
                            trial = run(seed, "outward", authority=ASSAY, plan=(start, digit, sign), **options)
                            name = f"pulse-{digit}-{sign:+d}-at-{start:02}"
                            row = save_trial(folder, writer, seed, "outward", name, pulses["outward"], trial, approximation, margin)
                            rows.append(row)
                            measures.append({**probe_measurement(reference, trial, coefficient=coefficient,
                                                                seed=seed, digit=digit, sign=sign, start=start),
                                             "trace": f"development/{tag}/{row['trace']}"})
                    if index % 12 == 0:
                        print(f"Development {tag}: {index}/{len(DEVELOPMENT_SEEDS)} seeds", flush=True)
        finally:
            env.close()
        write_rows(folder / "episodes.csv", rows)
        audit[tag] = {"trials": len(rows), "probe_pairs": len(rows) - len(DEVELOPMENT_SEEDS),
                      "frames": len(rows) * (STEPS + 1), "archived_replays": 1}
    write_rows(output / "probe-windows.csv", measures)
    return measures, audit


def calibrate(measures):
    candidates, routes = {}, {}
    for digit in DIGITS:
        by_sign = {}
        for sign in (-1, 1):
            trials = [row for row in measures if row["finger"] == digit and row["sign"] == sign]
            supported = [row for row in trials if row["true_support_at_start"]]
            distinct = len({(row["coefficient"], row["seed"]) for row in supported})
            gain = float(np.mean([row["gain_deg"] for row in supported])) if supported else None
            low_support = float(np.mean([row["increase_in_low_support_fraction"] for row in supported])) if supported else None
            new_drops = sum(row["new_drop"] for row in supported)
            by_sign[str(sign)] = {
                "probe_trials": len(trials), "true_support_at_start": len(supported), "distinct_pairs": distinct,
                "gain_deg": gain, "mean_low_support_increase": low_support, "new_drops": new_drops,
                "aborted": sum(row["aborted"] for row in supported),
                "qualified": bool(distinct >= MIN_DISTINCT_PAIRS and gain >= MIN_GAIN_DEG
                                  and low_support <= MAX_SUPPORT_LOSS and new_drops == 0),
            }
        candidates[digit] = by_sign
        accepted = [sign for sign in by_sign if by_sign[sign]["qualified"]]
        if accepted:
            sign = max(accepted, key=lambda value: by_sign[value]["gain_deg"])
            routes[digit] = {"sign": int(sign), "gain": by_sign[sign]["gain_deg"]}
    return {"routes": routes, "candidates": candidates}


def test_level(output, coefficient, *, common, initial_states):
    prepare(output)
    env = gym.make(ENV_ID)
    rows, repeats, prefixes, identical = [], 0, 0, 0
    protocol, pulses, drive, approximation, margin, routes = common
    try:
        run = executor(env, coefficient, pulses, drive, protocol["detector_threshold_m_s"],
                       controller_type=LoadedFingerController)
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = output_writer(file)
            for index, seed in enumerate(SEEDS, start=1):
                controls = {}
                for case in CASES:
                    reference = run(seed, case, authority=BASELINE, routes={}, approximations=(approximation,), margin=margin)
                    selected = run(seed, case, authority=CALIBRATED, routes=routes, approximations=(approximation,), margin=margin)
                    identical += verify_pair(reference, selected)
                    prefixes += 1
                    for name, trial in ((BASELINE, reference), (CALIBRATED, selected)):
                        trajectory, agent, _ = trial
                        np.testing.assert_array_equal(trajectory.states[0],
                                                      initial_states.setdefault(seed, trajectory.states[0].copy()))
                        if case == "control":
                            controls[name] = trajectory
                        else:
                            assert_shared_prefix(controls[name], trajectory, evaluation_start(seed))
                        if index == 1 and case == "outward":
                            duplicate = run(seed, case, authority=name, routes=routes if name == CALIBRATED else {},
                                            approximations=(approximation,), margin=margin)
                            assert_replay(trajectory, duplicate[0])
                            np.testing.assert_array_equal(agent.request_trace, duplicate[1].request_trace)
                            repeats += 1
                        rows.append(save_trial(output, writer, seed, case, name, pulses[case], trial, approximation, margin))
                if index % 16 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    return rows, {"trials": len(rows), "frames": len(rows) * (STEPS + 1), "verified_prefixes": prefixes,
                  "identical_action_pairs": identical, "replays": repeats}


def summarize(rows):
    results = aggregate_selection(rows, (BASELINE, CALIBRATED))
    selected = [row for row in rows if row["method"] == CALIBRATED]
    results["angular_pulses"] = {
        label: {"started": sum(row["angular_pulses_started"] for row in group),
                "aborted": sum(row["angular_pulses_aborted"] for row in group)}
        for label, group in {"disturbed": [row for row in selected if row["condition"] != "control"],
                             **{case: [row for row in selected if row["condition"] == case] for case in CASES}}.items()
    }
    for method in (BASELINE, CALIBRATED):
        for label in results["selection_metrics"][method]:
            subset = [row for row in rows if row["method"] == method and
                      row["condition"] in (CASES[1:] if label == "disturbed" else (label,))]
            results["selection_metrics"][method][label]["selected_thumb_frames"] = sum(
                row["finger_assist_frames"] - sum(row[f"selected_{name}_frames"] for name in ("ring", "middle", "index"))
                for row in subset)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/geometry-support-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/loaded-finger-yaw-v1"))
    args = parser.parse_args()
    protocol = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    fit = json.loads((args.previous / "filter-before-test.json").read_text(encoding="utf-8"))["selected"]
    if set(SEEDS).intersection((*protocol["test_seeds"], *protocol["development_seeds"])) or (
        not set(DEVELOPMENT_SEEDS).issubset(protocol["test_seeds"])
    ):
        raise ValueError("Calibration must use the previous block and test requires fresh seeds")
    pulses = {case: Pulse(**protocol["pulse_config"][case]) for case in CASES}
    drive = Drive(**protocol["drive"])
    approximation, margin = fit["approximation"], fit["margin_mm"] / 1000
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "detector_threshold_m_s": protocol["detector_threshold_m_s"],
        "shared_correction": protocol["shared_correction"], "pulse_config": protocol["pulse_config"], "drive": protocol["drive"],
        "coefficients": protocol["coefficients"], "filter": fit, "development_seeds": DEVELOPMENT_SEEDS, "test_seeds": SEEDS,
        "fingers": DIGITS, "burst_normalized": BURST, "burst_frames": BURST_FRAMES, "response_frames": RESPONSE_FRAMES,
        "opportunity_separation_frames": OPPORTUNITY_SEPARATION, "minimum_distinct_pairs": MIN_DISTINCT_PAIRS,
        "minimum_gain_deg": MIN_GAIN_DEG, "maximum_low_support_increase": MAX_SUPPORT_LOSS,
    })
    gym.register_envs(gymnasium_robotics)
    started = time.monotonic()
    measures, audit = development(args.output, args.previous, protocol, pulses, drive, approximation, margin)
    frozen = calibrate(measures)
    write_json(args.output / "calibration-before-test.json", {**frozen, "audit": audit})
    print(f"Frozen angular corrections: {frozen['routes']}", flush=True)

    common = protocol, pulses, drive, approximation, margin, frozen["routes"]
    episodes, reports, initial_states = [], {}, {}
    for coefficient in protocol["coefficients"]:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, audit = test_level(folder, coefficient, common=common, initial_states=initial_states)
        for row in rows:
            row["coefficient"] = label
        episodes.extend(rows)
        reports[label] = {**summarize(rows), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": summarize(episodes), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched loaded-finger study: {args.output}", flush=True)


if __name__ == "__main__":
    main()
