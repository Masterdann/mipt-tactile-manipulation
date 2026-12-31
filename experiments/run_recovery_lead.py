"""Measure the effect of scheduling the verified regrasp before nominal support loss."""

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
from record_rollout import (
    ENV_ID, LOSS_SAMPLES, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES,
    assert_replay, assert_shared_prefix, support_events,
)
from run_closed_loop import FRAME_COLUMNS, RECOVERY_STEPS
from run_grasp_verification import FRAME_EXTRAS, ZONE_RADIUS_M, GraspCheckedController, confirmed_drop_frames, resume_signals
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, log_episode, run_episode, write_rows
from run_resume_ramp import RAMP_STEPS, RETAIN_STEPS
from evaluate_reserved_friction import matched_reset
from tune_turning_a import evaluation_start, write_json


SEEDS = tuple(range(2700, 2764))
LEADS = (0, 1, 2, 3, 5, 8, 12)
PRIMARY_LEADS = LEADS[:-1]
FRAME_FIELDS = (
    "frames_from_nominal_loss", "frames_from_pulse_start", "scheduled_regrasp", "turn_scale", "regrasp_command",
)


class ScheduledController(GraspCheckedController):
    def __init__(self, *args, scheduled_frame, **kwargs):
        super().__init__(*args, arm="nominal", models=(), thresholds={}, **kwargs)
        self.scheduled_frame = scheduled_frame

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        self.capture_grasp_center(position)
        scheduled = len(self.modes) == self.scheduled_frame
        return float(scheduled), bool(scheduled and gate)


def nominal_target(run, start):
    support, losses = support_events(run.contact_forces)
    early = np.flatnonzero(losses[start + 1:start + RECOVERY_STEPS + 1])
    target = int(early[0]) + start + 1 if early.size else None
    return support, target


def schedule(agent, support, target, lead):
    if target is None:
        return None, "no_loss_within_window"
    frame = target - lead
    if frame < PULSE_START_STEP + STABLE_SAMPLES:
        return frame, "before_controller_available"
    if not agent.gates[frame]:
        return frame, "tactile_gate_unarmed"
    if lead > 0 and support[frame] < MIN_SUPPORTING_FINGERS:
        return frame, "nominal_support_already_low"
    return frame, "eligible"


def record(output, writer, seed, case, method, start, pulse, episode, *, target, reference=None, lead=None):
    run, agent, _ = episode
    assert len(run.time) == STEPS + 1 and sum(agent.alarms) <= 1
    frames = np.arange(len(run.time))
    signals = {
        **resume_signals(run, agent, "geometry"),
        "drop_confirmed_at_frame": confirmed_drop_frames(run),
        "frames_from_nominal_loss": frames - target if target is not None else np.full(len(frames), np.nan),
        "frames_from_pulse_start": frames - start,
        "scheduled_regrasp": frames == agent.scheduled_frame if agent.scheduled_frame is not None
        else np.zeros(len(frames), dtype=bool),
        "turn_scale": np.r_[agent.scales, np.nan],
        "regrasp_command": np.r_[agent.closures, np.nan],
    }
    row = log_episode(output, writer, seed, case, method, start, pulse, episode, extra_signals=signals)
    assert row["first_alarm_frame"] == agent.scheduled_frame == agent.pause_frame
    confirmed = np.flatnonzero(signals["drop_confirmed_at_frame"])
    if row["first_drop_frame"] is not None:
        assert confirmed[0] == row["first_drop_frame"] + STABLE_SAMPLES - 1
    else:
        assert not confirmed.size
    at = agent.scheduled_frame
    row.update(
        nominal_loss_frame=target, planned_lead_frames=lead, scheduled_frame=at,
        scheduled_at_or_before_pulse=at <= start if at is not None else None,
        reference_dropped=reference["dropped"] if reference is not None else row["dropped"],
        reference_drop_frame=reference["first_drop_frame"] if reference is not None else row["first_drop_frame"],
        drop_avoided=bool(reference is not None and reference["dropped"] and not row["dropped"]),
        new_drop=bool(reference is not None and not reference["dropped"] and row["dropped"]),
        ramp_completion_frame=agent.completion_frame,
        resume_blocked_frames=int(signals["resume_blocked_by_pose"].sum()),
    )
    return row


def verify_intervention(reference, trial, frame):
    nominal, _, _ = reference
    run, agent, _ = trial
    assert agent.pause_frame == frame
    assert_shared_prefix(nominal, run, frame)
    np.testing.assert_array_equal(nominal.actions[:frame], run.actions[:frame])
    np.testing.assert_array_equal(nominal.applied_force, run.applied_force)
    np.testing.assert_array_equal(nominal.motion.cube_in_palm_m[:frame + 1], run.motion.cube_in_palm_m[:frame + 1])


def run_coefficient(output, coefficient, *, drive, pulses, initial_states):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, eligibility, pairs, replays = [], [], 0, 0
    try:
        raw = env.unwrapped
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        groups = sensor_groups(raw)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        reset_scene = matched_reset(raw.model, coefficient)

        def execute(seed, case, scheduled=None):
            return run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                               evaluation_start(seed), pulses[case], reset_scene=reset_scene,
                               controller=partial(ScheduledController, scheduled_frame=scheduled))

        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS])
            writer.writeheader()
            for index, seed in enumerate(SEEDS, start=1):
                start = evaluation_start(seed)
                control = execute(seed, "control")
                state = control[0].states[0]
                np.testing.assert_array_equal(state, initial_states.setdefault(seed, state.copy()))
                rows.append(record(output, writer, seed, "control", "nominal", start, pulses["control"], control, target=None))
                for case in CASES[1:]:
                    reference = execute(seed, case)
                    assert_shared_prefix(control[0], reference[0], start)
                    support, target = nominal_target(reference[0], start)
                    baseline = record(output, writer, seed, case, "nominal", start, pulses[case], reference, target=target)
                    rows.append(baseline)
                    for lead in LEADS:
                        frame, reason = schedule(reference[1], support, target, lead)
                        eligibility.append({
                            "seed": seed, "condition": case, "lead_frames": lead, "nominal_loss_frame": target,
                            "nominal_dropped": baseline["dropped"], "scheduled_frame": frame, "status": reason,
                        })
                        if reason != "eligible":
                            continue
                        trial = execute(seed, case, frame)
                        verify_intervention(reference, trial, frame)
                        pairs += 1
                        if index <= 2 and case == "outward" and lead in (0, 5):
                            repeat = execute(seed, case, frame)
                            assert_replay(trial[0], repeat[0])
                            np.testing.assert_array_equal(trial[1].modes, repeat[1].modes)
                            replays += 1
                        rows.append(record(output, writer, seed, case, f"lead-{lead:02}", start, pulses[case],
                                           trial, target=target, reference=baseline, lead=lead))
                if index % 16 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds · {pairs} timing pairs", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    write_rows(output / "eligibility.csv", eligibility)
    return rows, eligibility, {"paired_prefixes": pairs, "replays": replays, "trials": len(rows),
                                "frames": len(rows) * (STEPS + 1)}


def bootstrap_effect(pairs, metric):
    if not pairs:
        return None
    totals = {}
    for trial, nominal in pairs:
        delta, count = totals.get(trial["seed"], (0, 0))
        totals[trial["seed"]] = delta + float(trial[metric]) - float(nominal[metric]), count + 1
    sums, counts = np.asarray(list(totals.values())).T
    samples = np.random.default_rng(2023).integers(0, len(sums), size=(5000, len(sums)))
    estimate = sums.sum() / counts.sum()
    interval = np.quantile(sums[samples].sum(axis=1) / counts[samples].sum(axis=1), [.025, .975])
    return {"delta": float(estimate), "seed_cluster_ci_95": interval.tolist()}


def effect_summary(pairs, *, intervals=True):
    trials = [trial for trial, _ in pairs]
    nominal = [base for _, base in pairs]
    before = [trial for trial in trials if trial["scheduled_at_or_before_pulse"]]
    report = {
        "pairs": len(pairs), "nominal_drops": sum(row["dropped"] for row in nominal),
        "drops": sum(row["dropped"] for row in trials), "drops_avoided": sum(row["drop_avoided"] for row in trials),
        "new_drops": sum(row["new_drop"] for row in trials),
        "at_or_before_pulse": len(before), "avoided_at_or_before_pulse": sum(row["drop_avoided"] for row in before),
        "new_drops_at_or_before_pulse": sum(row["new_drop"] for row in before),
        "nominal_recovered": sum(row["recovered_by_deadline"] for row in nominal),
        "recovered": sum(row["recovered_by_deadline"] for row in trials),
        "nominal_joint": sum(row["recovery_and_goal"] for row in nominal),
        "joint": sum(row["recovery_and_goal"] for row in trials),
        "nominal_goal": sum(row["goal_reached"] for row in nominal), "goal": sum(row["goal_reached"] for row in trials),
        "nominal_mean_yaw_error_deg": float(np.mean([row["final_yaw_error_deg"] for row in nominal])) if pairs else None,
        "mean_yaw_error_deg": float(np.mean([row["final_yaw_error_deg"] for row in trials])) if pairs else None,
    }
    if intervals:
        report["paired_drop_effect"] = bootstrap_effect(pairs, "dropped")
        report["paired_joint_effect"] = bootstrap_effect(pairs, "recovery_and_goal")
    return report


def summarize(episodes):
    # The coefficient is part of the match key, while bootstrapping keeps each scenario seed together.
    key_for = lambda row: (row["coefficient"], row["seed"], row["condition"])
    disturbed = [row for row in episodes if row["condition"] != "control"]
    nominal = {key_for(row): row for row in disturbed if row["method"] == "nominal"}
    trials = {lead: {key_for(row): row for row in disturbed if row["planned_lead_frames"] == lead} for lead in LEADS}
    primary = set.intersection(*(set(trials[lead]) for lead in PRIMARY_LEADS))
    full = primary.intersection(trials[LEADS[-1]])

    def by_lead(keys, leads):
        result = {}
        for lead in leads:
            group = [(trials[lead][key], nominal[key]) for key in sorted(keys.intersection(trials[lead]))]
            result[str(lead)] = effect_summary(group)
            if keys is primary:
                result[str(lead)]["by_case"] = {
                    case: effect_summary([pair for pair in group if pair[0]["condition"] == case], intervals=False)
                    for case in CASES[1:]
                }
        return result

    return {
        "nominal_disturbed_trials": len(nominal),
        "nominal_disturbed_drops": sum(row["dropped"] for row in nominal.values()),
        "nominal_trials_with_anchored_loss": sum(row["nominal_loss_frame"] is not None for row in nominal.values()),
        "nominal_drops_with_anchored_loss": sum(row["dropped"] and row["nominal_loss_frame"] is not None
                                              for row in nominal.values()),
        "common_0_to_8": by_lead(primary, PRIMARY_LEADS), "common_0_to_12": by_lead(full, LEADS),
        "all_eligible_by_lead": by_lead(set(nominal), LEADS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/grasp-verification-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/recovery-lead-v1"))
    args = parser.parse_args()
    previous = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    alarm_protocol = previous["source_trigger_protocol"]
    used = {*previous["test_seeds"], *alarm_protocol["test_seeds"], *alarm_protocol["calibration_seeds"]}
    if used.intersection(SEEDS):
        raise ValueError("Timing evaluation must use fresh scenario seeds")
    expected = {"frame_anchor": PULSE_START_STEP, "radius_m": ZONE_RADIUS_M,
                "coordinate_frame": "palm local", "stable_frames_inside": STABLE_SAMPLES}
    if previous["zone"] != expected or alarm_protocol["pause_min_steps"] != ScheduledController.pause_min_steps or (
        alarm_protocol["ramp_steps"] != RAMP_STEPS or alarm_protocol["retain_grip_steps"] != RETAIN_STEPS
        or alarm_protocol["pulse_schedule_rng_suffix"] != 9
    ):
        raise ValueError("The verified ramp and pulse schedule must match the preceding benchmark")
    coefficients = alarm_protocol["test_coefficients"]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "seeds": SEEDS, "coefficients": coefficients,
        "pulse_config": alarm_protocol["pulse_config"], "drive": alarm_protocol["drive"],
        "nominal_acute_loss_window_frames_after_pulse": RECOVERY_STEPS, "loss_confirmation_frames": LOSS_SAMPLES,
        "leads_frames": LEADS, "common_cohort_primary_leads": PRIMARY_LEADS,
        "require_nominal_support_at_positive_lead": MIN_SUPPORTING_FINGERS, "zone": expected,
        "pause_min_steps": ScheduledController.pause_min_steps, "ramp_steps": RAMP_STEPS,
        "retain_grip_steps": RETAIN_STEPS, "trigger": "schedule relative to the completed nominal trajectory",
        "primary_metric": "paired changes in the number of drops, with avoided and new drops separated",
    })
    gym.register_envs(gymnasium_robotics)
    drive = Drive(**alarm_protocol["drive"])
    pulses = {case: Pulse(**alarm_protocol["pulse_config"][case]) for case in CASES}
    initial_states, episodes, reports = {}, [], {}
    started = time.monotonic()
    for coefficient in coefficients:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, eligibility, audit = run_coefficient(folder, coefficient, drive=drive, pulses=pulses, initial_states=initial_states)
        for row in rows:
            row["coefficient"] = label
        episodes.extend(rows)
        reasons = {name: sum(row["status"] == name for row in eligibility) for name in sorted({row["status"] for row in eligibility})}
        reports[label] = {**summarize(rows), "audit": audit, "eligibility_reasons": reasons}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "overall": summarize(episodes), "by_coefficient": reports, "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched timing sweeps: {args.output}", flush=True)


if __name__ == "__main__":
    main()
