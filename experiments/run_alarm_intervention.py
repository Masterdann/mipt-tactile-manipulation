"""Estimate the paired effect of acting on the fixed Δv alarm."""

import argparse
import csv
import gzip
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, assert_replay
from run_closed_loop import BOOTSTRAP_REPS, BOOTSTRAP_SEED, FRAME_COLUMNS, RECOVERY_STEPS
from run_detector_fusion import TACTILE_HISTORY, tactile_unloading
from run_gradual_alarm_pilot import DIRECTION, FIXED_THRESHOLD, FRICTIONS, PROFILES, STEP_S, read_json
from run_grasp_verification import FRAME_EXTRAS, ZONE_RADIUS_M, confirmed_drop_frames, resume_signals
from run_pause_regrasp import ACTUATORS, EXTRA_COLUMNS, STEPS, Drive, Pulse, log_episode, run_episode, write_rows
from run_yaw_dose import BURST, BURST_FRAMES, GUARDED, RESPONSE_FRAMES, DoseController
from tune_turning_a import evaluation_start, write_json

SEEDS = tuple(range(5200, 5264))
SMOKE_SEEDS = (5100, 5101)
ARMS = {"continue": "feedback", "intervene": "regrasp"}
METRICS = (
    "dropped", "recovered_by_deadline", "goal_reached", "recovery_and_goal", "final_yaw_deg",
    "final_yaw_error_deg", "low_support_after_alarm_s",
)
FRAME_FIELDS = (
    "friction", *FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS,
    "velocity_change_m_s", "turn_command", "turn_scale", "regrasp_command",
    "selected_finger", "auxiliary_finger_command",
    *(f"command_{digit}" for digit in ACTUATORS),
)
FEATURE_NAMES = (
    "delta_v_m_s", "estimated_supports", "unloading_ratio", "grasp_margin_m",
    "alarm_cube_palm_x_m", "alarm_cube_palm_y_m", "alarm_cube_palm_z_m",
)
GROUPS = {
    "estimated_supports_lt_2": lambda row: row["estimated_supports"] < MIN_SUPPORTING_FINGERS,
    "unloading_ge_0_25": lambda row: row["unloading_ratio"] >= .25,
    "delta_v_ge_2x": lambda row: row["delta_v_m_s"] >= 2 * FIXED_THRESHOLD,
}


def controller_from(prior):
    mismatch = (prior["detector_threshold_m_s"], tuple(prior["coefficients"]), prior["burst_normalized"],
                prior["standard_burst_frames"], prior["minimum_frames_between_starts"])
    assert mismatch == (FIXED_THRESHOLD, FRICTIONS, BURST, BURST_FRAMES, RESPONSE_FRAMES)
    return partial(DoseController, threshold=FIXED_THRESHOLD, authority=GUARDED, require_companion=True,
                   routes=prior["routes"], approximations=(prior["filter"]["approximation"],),
                   margin=prior["filter"]["margin_mm"] / 1000)


def verify_pair(first, second, expected):
    run, agent, _ = first
    other, treated, _ = second
    np.testing.assert_array_equal(run.applied_force, expected)
    np.testing.assert_array_equal(other.applied_force, expected)
    np.testing.assert_array_equal(agent.alarms, treated.alarms)
    indices = np.flatnonzero(agent.alarms)
    assert len(indices) <= 1 and len(run.time) == len(other.time) == STEPS + 1
    assert agent.pause_frame is None and agent.resume_frame is None
    assert not any(agent.closures) and not any(agent.auxiliary_trace)
    np.testing.assert_array_equal(run.actions, agent.nominal)
    alarm = int(indices[0]) if indices.size else None
    assert treated.pause_frame == alarm
    end = STEPS if alarm is None else alarm
    for name in ("time", "states", "poses", "contact_forces"):
        np.testing.assert_array_equal(getattr(run, name)[:end + 1], getattr(other, name)[:end + 1], err_msg=name)
    for name in ("cube_in_palm_m", "cube_above_palm_m", "palm_quat", "cube_quat",
                 "finger_tangential_speed_m_s"):
        np.testing.assert_array_equal(getattr(run.motion, name)[:end + 1],
                                      getattr(other.motion, name)[:end + 1], err_msg=name)
    for name in ("scores", "gates", "counts", "peaks_trace", "velocity_changes"):
        np.testing.assert_array_equal(getattr(agent, name)[:end + 1], getattr(treated, name)[:end + 1], err_msg=name)
    np.testing.assert_array_equal(run.actions[:end], other.actions[:end])
    if alarm is None:
        assert_replay(run, other)
    return alarm


def verify_archive(execute, source, prior):
    seed, condition = 4132, "outward"
    pulse = Pulse(**prior["pulse_config"][condition])
    run, agent, _ = execute(seed, "intervene", pulse)
    path = source / "mu-0.65" / "traces" / f"{seed}-{condition}-{GUARDED}.npz"
    with np.load(path) as old:
        expected = {
            "observation": run.states, "cube_pose": run.poses, "executed_action": run.actions,
            "applied_force_world_n": run.applied_force[:, None] * pulse.direction,
            "alarm": agent.alarms, "ramp_index": np.r_[agent.progress_trace, -1],
            "selected_finger": np.array([*agent.selected_trace, ""]),
        }
        for key, value in expected.items():
            np.testing.assert_array_equal(old[key], value, err_msg=key)
    return str(path)


def features_at_alarm(episode, alarm):
    if alarm is None:
        return dict.fromkeys(FEATURE_NAMES)
    run, agent, _ = episode
    peaks = np.asarray(agent.peaks_trace[alarm - TACTILE_HISTORY:alarm + 1])
    assert peaks.shape == (TACTILE_HISTORY + 1, len(ACTUATORS))
    position = run.motion.cube_in_palm_m[alarm]
    margin = ZONE_RADIUS_M - np.linalg.norm(position - run.motion.cube_in_palm_m[PULSE_START_STEP])
    return dict(zip(FEATURE_NAMES, (
        agent.velocity_changes[alarm], int(agent.counts[alarm]),
        float(tactile_unloading(peaks[-1], np.median(peaks[:-1], axis=0))), float(margin), *map(float, position),
    )))


def log_trial(folder, writer, seed, coefficient, case, arm, pulse, episode, alarm, *, start=None, profile=None,
              extra_signals=None):
    if start is None:
        start = evaluation_start(seed)
    run, agent, _ = episode
    pad = lambda values: np.r_[values, np.nan]
    signals = {
        **resume_signals(run, agent, "geometry"), "velocity_change_m_s": pad(agent.velocity_changes),
        "drop_confirmed_at_frame": confirmed_drop_frames(run),
        "turn_command": pad(agent.turn_trace), "turn_scale": pad(agent.scales),
        "regrasp_command": pad(agent.closures), "selected_finger": np.array([*agent.selected_trace, ""]),
        "auxiliary_finger_command": pad(agent.auxiliary_trace),
        "friction": np.full(len(run.time), coefficient),
        **{f"command_{digit}": pad(run.actions[:, joint]) for digit, joint in agent.actuators.items()},
    }
    if extra_signals:
        signals.update(extra_signals)
    row = log_episode(folder, writer, seed, case, arm, start, pulse, episode, extra_signals=signals)
    row.update(
        corrected_before_or_at_pulse=agent.pause_frame is not None and agent.pause_frame <= start,
        pulse_strength_n=float(run.applied_force.max()),
        planned_impulse_n_s=float(sum(PROFILES[case] if profile is None else profile) * STEP_S),
    )
    if alarm is not None and alarm + RECOVERY_STEPS <= STEPS:
        with np.load(folder / row["trace"]) as trace:
            low = trace["supporting_fingers"][alarm + 1:alarm + RECOVERY_STEPS + 1] < MIN_SUPPORTING_FINGERS
        duration = float(low.sum() * STEP_S)
    else:
        duration = None
    return {**row, "friction": coefficient, "trace": f"{folder.name}/{row['trace']}",
            "ramp_completion_frame": agent.completion_frame, "low_support_after_alarm_s": duration}


def pair_row(first, second, features):
    alarm, start = first["first_alarm_frame"], first["pulse_start_action"]
    phase = None if alarm is None else "pre" if alarm < start else "at" if alarm == start else "post"
    row = {key: first[key] for key in ("seed", "friction", "condition", "pulse_start_action", "first_alarm_frame")}
    row.update(alarm_phase=phase, **features)
    for metric in METRICS:
        a, b = first[metric], second[metric]
        row.update({f"{metric}_continue": a, f"{metric}_intervene": b,
                    f"{metric}_delta": None if a is None else float(b) - float(a)})
    return row


def paired_counts(rows, metric):
    both_negative = sum(not row[f"{metric}_continue"] and not row[f"{metric}_intervene"] for row in rows)
    both_positive = sum(row[f"{metric}_continue"] and row[f"{metric}_intervene"] for row in rows)
    gained = sum(not row[f"{metric}_continue"] and row[f"{metric}_intervene"] for row in rows)
    return both_negative, both_positive, gained, len(rows) - both_negative - both_positive - gained


def report(rows, seeds, sample):
    both_survive, both_drop, new_drop, avoided = paired_counts(rows, "dropped")
    both_fail, both_succeed, new_success, lost_success = paired_counts(rows, "recovery_and_goal")
    stats = {
        "pairs": len(rows), "seeds": len({row["seed"] for row in rows}),
        "alarm_phases": {phase: sum(row["alarm_phase"] == phase for row in rows)
                         for phase in ("pre", "at", "post")},
        "no_alarm": sum(row["alarm_phase"] is None for row in rows),
        "drop_outcomes": {"both_survive": both_survive, "both_drop": both_drop, "avoided": avoided, "new": new_drop},
        "joint_outcomes": {"both_fail": both_fail, "both_succeed": both_succeed,
                           "new_success": new_success, "lost_success": lost_success},
        "metrics": {},
    }
    index = {seed: i for i, seed in enumerate(seeds)}
    for metric in METRICS:
        present = [row for row in rows if row[f"{metric}_delta"] is not None]
        if not present:
            stats["metrics"][metric] = {"n": 0}
            continue
        cluster = np.array([index[row["seed"]] for row in present])
        delta = np.array([row[f"{metric}_delta"] for row in present])
        values = np.bincount(cluster, weights=delta, minlength=len(seeds))[sample].sum(axis=1)
        n = np.bincount(cluster, minlength=len(seeds))[sample].sum(axis=1)
        valid = n > 0
        stats["metrics"][metric] = {
            "n": len(present), **{arm: float(np.mean([row[f"{metric}_{arm}"] for row in present])) for arm in ARMS},
            "delta": float(delta.mean()), "ci_95": np.quantile(values[valid] / n[valid], [.025, .975]).tolist(),
        }
    return stats


def diagnostic_group(rows):
    both_survive, both_drop, new_drop, avoided = paired_counts(rows, "dropped")
    _, _, new_success, lost_success = paired_counts(rows, "recovery_and_goal")
    return {"pairs": len(rows), "seeds": len({row["seed"] for row in rows}), "both_survive": both_survive,
            "both_drop": both_drop, "drops_avoided": avoided, "new_drops": new_drop,
            "joint_success_gained": new_success, "joint_success_lost": lost_success}


def summarize(pairs, seeds, audit):
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))
    summarize_rows = lambda rows: report(rows, seeds, sampled)
    perturbed = [row for row in pairs if row["condition"] != "control"]
    alarmed = [row for row in pairs if row["first_alarm_frame"] is not None]

    def by_friction(rows):
        return {f"{mu:.2f}": summarize_rows([row for row in rows if row["friction"] == mu]) for mu in FRICTIONS}

    per_case = {case: [row for row in pairs if row["condition"] == case] for case in PROFILES}
    return {
        "audit": audit, "primary_perturbed": summarize_rows(perturbed),
        "by_condition": {case: summarize_rows(rows) for case, rows in per_case.items()},
        "perturbed_by_friction": by_friction(perturbed),
        "by_condition_friction": {case: by_friction(rows) for case, rows in per_case.items()},
        "alarmed_by_condition": {case: summarize_rows([row for row in rows if row["first_alarm_frame"] is not None])
                                 for case, rows in per_case.items()},
        "alarmed_perturbed": summarize_rows([row for row in alarmed if row["condition"] != "control"]),
        "alarm_features": {
            population: {name: {"yes": diagnostic_group([row for row in rows if split(row)]),
                                "no": diagnostic_group([row for row in rows if not split(row)])}
                         for name, split in GROUPS.items()}
            for population, rows in {"perturbed": [row for row in alarmed if row["condition"] != "control"],
                                     "control": [row for row in alarmed if row["condition"] == "control"]}.items()
        },
    }


def plot(output, summary):
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    cases = ("control", "abrupt", "ramp")
    x = np.arange(len(cases))
    for shift, (label, key, color) in zip((-.18, .18), (
        ("Caídas evitadas", "avoided", "#0f766e"), ("Caídas nuevas", "new", "#b45309"),
    )):
        bars = ax.bar(x + shift, [summary["by_condition"][case]["drop_outcomes"][key] for case in cases],
                      width=.32, label=label, color=color)
        ax.bar_label(bars)
    ax.set_xticks(x, ["Sin pulso", "Subida brusca", "Rampa ascendente"])
    ax.set_ylabel("Pares")
    ax.margins(y=.16)
    ax.legend()
    fig.savefig(output / "alarm-intervention.png", dpi=160)


def evaluate(output, source, prior, seeds):
    pairs, episodes = [], []
    audit = {"pairs_verified": 0, "no_alarm_exact": 0, "sample_replays": 0, "archived_replay": None}
    drive = Drive(**prior["drive"])
    controller = controller_from(prior)
    initial_states = {}
    with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        for coefficient in FRICTIONS:
            folder = output / f"mu-{coefficient:.2f}"
            (folder / "traces").mkdir(parents=True)
            env = gym.make(ENV_ID)
            try:
                raw = env.unwrapped
                groups = sensor_groups(raw)
                actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
                reset = matched_reset(raw.model, coefficient)
                hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)

                def execute(seed, arm, pulse, profile=None):
                    return run_episode(env, seed, hold, ARMS[arm], drive, groups, actuators,
                                       evaluation_start(seed), pulse, controller=controller, reset_scene=reset,
                                       pulse_profile_n=profile)

                if coefficient == .65:
                    audit["archived_replay"] = verify_archive(execute, source, prior)
                for index, seed in enumerate(seeds, 1):
                    start = evaluation_start(seed)
                    for case, profile in PROFILES.items():
                        pulse = Pulse(DIRECTION, 0., len(profile))
                        first, second = [execute(seed, arm, pulse, profile) for arm in ARMS]
                        expected = np.zeros(STEPS)
                        expected[start:start + len(profile)] = profile
                        alarm = verify_pair(first, second, expected)
                        init = first[0].states[0]
                        np.testing.assert_array_equal(init, initial_states.setdefault(seed, init.copy()))
                        audit["pairs_verified"] += 1
                        audit["no_alarm_exact"] += int(alarm is None)
                        if index == 1 and case in ("abrupt", "ramp"):
                            for arm, trial in zip(ARMS, (first, second)):
                                replay = execute(seed, arm, pulse, profile)
                                assert_replay(trial[0], replay[0])
                                for field in ("scores", "gates", "alarms", "progress_trace", "auxiliary_trace"):
                                    np.testing.assert_array_equal(getattr(trial[1], field), getattr(replay[1], field))
                                audit["sample_replays"] += 1
                        rows = [log_trial(folder, writer, seed, coefficient, case, arm, pulse, trial, alarm)
                                for arm, trial in zip(ARMS, (first, second))]
                        episodes.extend({**row, **features_at_alarm(first, alarm)} for row in rows)
                        pairs.append(pair_row(*rows, features_at_alarm(first, alarm)))
                    if index % 16 == 0 or index == len(seeds):
                        print(f"μ={coefficient:.2f} · {index}/{len(seeds)} seeds", flush=True)
            finally:
                env.close()
    write_rows(output / "episodes.csv", episodes)
    write_rows(output / "pairs.csv", pairs)
    summary = summarize(pairs, seeds, audit)
    write_json(output / "summary.json", summary)
    plot(output, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/alarm-intervention-v1"))
    parser.add_argument("--smoke", action="store_true", help="Use two non-test seeds and a temporary output")
    args = parser.parse_args()
    prior = read_json(args.source / "protocol.json")
    gym.register_envs(gymnasium_robotics)
    if args.smoke:
        with TemporaryDirectory(prefix="alarm-intervention-smoke-") as sample:
            summary = evaluate(Path(sample), args.source, prior, SMOKE_SEEDS)
            print(f"Smoke passed: {summary['audit']}", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "environment": ENV_ID, "source": str(args.source), "seeds": SEEDS, "frictions": FRICTIONS,
        "arms": ARMS, "drive": prior["drive"], "shared_correction": prior["shared_correction"],
        "threshold_m_s": FIXED_THRESHOLD, "filter": prior["filter"], "routes": prior["routes"],
        "angular_burst_normalized": BURST, "angular_burst_frames": BURST_FRAMES,
        "minimum_frames_between_angular_starts": RESPONSE_FRAMES, "require_companion": True,
        "pulse_profiles_n": PROFILES, "pulse_direction_world": DIRECTION,
        "pulse_start": "evaluation_start(seed); force on action p after observing frame p",
        "alarm": "First eligible fixed Δv alarm. Same online input and score through the alarm.",
        "intervention": "Frozen guarded yaw-dose regrasp, with no additional closure beyond the frozen maneuver",
        "primary": "Intervene minus continue drop risk across all abrupt and ramp pairs",
        "recovery": "Standard physical-grasp recovery by pulse start + 12 frames, regardless of preceding loss",
        "low_support_after_alarm_s": "Count physical support <2 at frames a+1 through a+12 times 0.04 s, complete windows",
        "alarm_features": {"unloading_history_frames": TACTILE_HISTORY, "unloading_group_threshold": .25,
                           "delta_v_group_threshold_m_s": 2 * FIXED_THRESHOLD, "support_group_threshold": 2,
                           "grasp_margin_m": "Frozen zone radius less distance to palm-relative anchor at frame 15"},
        "bootstrap": {"unit": "seed, retaining all friction and scenario rows", "reps": BOOTSTRAP_REPS,
                      "seed": BOOTSTRAP_SEED, "confidence": .95, "delta": "intervene minus continue"},
        "step_s": STEP_S, "terminal_frame": STEPS,
    })
    evaluate(args.output, args.source, prior, SEEDS)
    print(f"Completed matched alarm intervention assay: {args.output}", flush=True)


if __name__ == "__main__":
    main()
