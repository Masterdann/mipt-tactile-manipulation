"""Measure causal warning opportunities on matched nominal abrupt and gradual rollouts."""

import argparse
import csv
import gzip
from functools import partial
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from analyze_alarm_margin import (
    ALARM_FRAMES, FRICTIONS, HORIZON, LABEL_FRAMES, TARGET_WINDOW,
    decisions, field_or_blank, read_json, threshold_crossings, total,
)
from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import (
    CONTACT_GROUPS, ENV_ID, LOSS_SAMPLES, REPLAY_ATOL, STABLE_SAMPLES, SUPPORT_THRESHOLD_N,
    TOUCH_CHANNELS, assert_replay, assert_shared_prefix, support_events,
)
from run_detector_fusion import TACTILE_HISTORY, tactile_unloading
from run_grip_comparison import GripController
from run_pause_regrasp import ACTUATORS, STEPS, Drive, Pulse, run_episode
from tune_turning_a import evaluation_start, write_json

SPLITS = {"development": tuple(range(5000, 5016)), "evaluation": tuple(range(5016, 5032))}
PROFILES = {"control": (0.,), "abrupt": (4.,) * 4, "ramp": tuple(16 * k / 36 for k in range(1, 9))}
DIRECTION = (0., 0., 1.)
STEP_S = .04
TOUCH_DIFFERENCE_N = .01
SENSITIVITY_WINDOW = 16
FIXED = "velocity_change"
FIXED_THRESHOLD = .011155927847358594
METHODS = (FIXED, "unloading")
METRICS = (
    "alarm", "false_alarm", "control_alarm", "hit_1_5", "hit_2_5", "hit_postpulse_2_5",
    "hit_pre_or_at_pulse_2_5", "perturbed_pre_pulse_alarm", "perturbed_at_pulse_alarm",
    "perturbed_postpulse_alarm", "tactile_distinct_postpulse_hit_2_5", "earlier_than_fixed",
    "coverage_when_fixed_no_pre_loss_alarm",
)
OPPORTUNITIES = ("postpulse_eligible_2_5", "tactile_distinct_2_5",
                 "earlier_than_fixed", "coverage_when_fixed_no_pre_loss_alarm")


def simulate_split(seeds, drive):
    episodes = []
    audit = {"validated_force_and_nominal": 0, "matched_prefixes": 0, "deterministic_replays": 0,
             "initial_states_matched_across_friction": 0}
    initial_states = {}
    for coefficient in FRICTIONS:
        env = gym.make(ENV_ID)
        try:
            raw = env.unwrapped
            actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
            groups = sensor_groups(raw)
            hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
            reset_scene = matched_reset(raw.model, coefficient)
            controller = partial(GripController, variant="nominal", scorer=FIXED, threshold=FIXED_THRESHOLD)
            for seed in seeds:
                start = evaluation_start(seed)
                for case, magnitudes in PROFILES.items():
                    pulse = Pulse(DIRECTION, 0., len(magnitudes)) if case == "ramp" else Pulse(
                        DIRECTION, magnitudes[0], len(magnitudes))
                    profile = magnitudes if case == "ramp" else None
                    args = env, seed, hold, "regrasp", drive, groups, actuators, start, pulse
                    kwargs = dict(controller=controller, reset_scene=reset_scene, pulse_profile_n=profile)
                    run, agent, _ = run_episode(*args, **kwargs)
                    np.testing.assert_array_equal(run.states[0], initial_states.setdefault(seed, run.states[0].copy()))
                    audit["initial_states_matched_across_friction"] += int(coefficient != FRICTIONS[0] and case == "control")
                    np.testing.assert_allclose(np.diff(run.time), STEP_S, atol=REPLAY_ATOL, rtol=0)
                    assert len(run.time) == STEPS + 1
                    np.testing.assert_array_equal(raw.data.xfrc_applied[raw.model.body("object").id, :3], 0.)
                    expected = np.zeros(STEPS)
                    expected[start:start + len(magnitudes)] = magnitudes
                    np.testing.assert_array_equal(run.applied_force, expected)
                    applied_world = run.applied_force[:, None] * np.asarray(pulse.direction)
                    np.testing.assert_array_equal(applied_world[:, :2], 0.)
                    np.testing.assert_allclose(applied_world.sum(axis=0) * STEP_S,
                                               [0., 0., 0. if case == "control" else .64], atol=1e-12, rtol=0)
                    np.testing.assert_array_equal(run.actions, agent.nominal)
                    assert not any(agent.alarms) and not any(agent.light_trace) and not any(agent.burst_trace)
                    audit["validated_force_and_nominal"] += 1
                    gate = np.asarray(agent.gates)
                    if case == "control":
                        control, control_gate = run, gate
                    else:
                        assert_shared_prefix(control, run, start)
                        np.testing.assert_array_equal(control.actions[:start], run.actions[:start])
                        np.testing.assert_array_equal(control_gate[:start + 1], gate[:start + 1])
                        np.testing.assert_allclose(control.motion.cube_in_palm_m[:start + 1],
                                                   run.motion.cube_in_palm_m[:start + 1], atol=REPLAY_ATOL, rtol=0)
                        audit["matched_prefixes"] += 1
                    if seed == seeds[0]:
                        replay, repeat_agent, _ = run_episode(*args, **kwargs)
                        assert_replay(run, replay)
                        np.testing.assert_array_equal(gate, repeat_agent.gates)
                        np.testing.assert_array_equal(agent.velocity_changes, repeat_agent.velocity_changes)
                        audit["deterministic_replays"] += 1
                    counts, onsets = support_events(run.contact_forces)
                    first = np.flatnonzero(onsets & (LABEL_FRAMES > start))
                    first = int(first[0]) if first.size else -1
                    target = first if case != "control" and start < first <= start + TARGET_WINDOW else -1
                    eligible = gate & (ALARM_FRAMES + HORIZON + LOSS_SAMPLES - 1 < len(onsets))
                    target_lead = target - ALARM_FRAMES
                    actual_tactile = run.states[:, -TOUCH_CHANNELS:]
                    touch_difference = np.max(np.abs(actual_tactile - control.states[:, -TOUCH_CHANNELS:]), axis=1)
                    episodes.append(dict(
                        seed=seed, friction=coefficient, scenario=case, pulse_start=start, time_s=run.time,
                        first_postpulse_loss=first, target_frame=target,
                        target_eligible=bool(np.any(eligible & (target_lead >= 1) & (target_lead <= HORIZON))),
                        counts=counts, onsets=onsets, contact_force=run.contact_forces, applied_world=applied_world,
                        gate=gate, eligible=eligible, tactile=actual_tactile[:-1], touch_difference=touch_difference,
                        velocity_change=np.asarray(agent.velocity_changes),
                    ))
        finally:
            env.close()
    data = {field: np.asarray([episode[field] for episode in episodes]) for field in episodes[0]}
    leads = LABEL_FRAMES[None, :] - ALARM_FRAMES[:, None]
    data["future_loss"] = (data["onsets"][:, None, :] & (leads >= 1) & (leads <= HORIZON)).any(axis=2)
    return data, groups, audit


def compute_unloading(data, groups):
    tactile = data["tactile"]
    peaks = np.stack([tactile[:, :, groups[digit]].max(axis=-1) for digit in ACTUATORS], axis=-1)
    history = np.lib.stride_tricks.sliding_window_view(peaks, TACTILE_HISTORY, axis=1)
    unloading = tactile_unloading(peaks[:, TACTILE_HISTORY:], np.median(history[:, :-1], axis=-1))
    data["unloading"] = np.c_[np.full((len(peaks), TACTILE_HISTORY), np.nan), unloading]
    for method in METHODS:
        assert np.isfinite(data[method][data["eligible"]]).all(), method


def freeze_thresholds(data):
    base = decisions(data, threshold_crossings(data, FIXED, FIXED_THRESHOLD))
    limits = {metric: total(base, metric) for metric in ("false_alarm", "control_alarm")}
    thresholds, search = {FIXED: FIXED_THRESHOLD}, {}
    for method in METHODS[1:]:
        scores = np.where(data["eligible"], data[method], -np.inf)
        previous = np.c_[np.full(len(scores), -np.inf), np.maximum.accumulate(scores, axis=1)[:, :-1]]
        candidates = np.unique(scores[scores > previous])
        best, threshold, feasible = (0, 0, 0, np.inf), None, 1
        for candidate in candidates:
            measures = decisions(data, scores >= candidate)
            if any(total(measures, metric) > limit for metric, limit in limits.items()):
                continue
            feasible += 1
            key = (total(measures, "hit_postpulse_2_5"), total(measures, "hit_2_5"),
                   -total(measures, "false_alarm"), candidate)
            if key > best:
                best, threshold = key, float(candidate)
        thresholds[method] = threshold
        search[method] = {"candidates_including_no_alarm": len(candidates) + 1, "feasible_including_no_alarm": feasible}
    return {"thresholds": thresholds, "development_limits": limits, "development_search": search}


def score_decisions(data, thresholds):
    crossings = {method: threshold_crossings(data, method, thresholds[method]) for method in METHODS}
    results = {method: decisions(data, values) for method, values in crossings.items()}
    lead = data["target_frame"][:, None] - ALARM_FRAMES
    postpulse = ALARM_FRAMES > data["pulse_start"][:, None]
    available = data["eligible"] & postpulse & (lead >= 2) & (lead <= HORIZON)
    distinct = available & (data["touch_difference"][:, :-1] >= TOUCH_DIFFERENCE_N)
    fixed_alarm = results[FIXED]["alarm_frame"]
    fixed_before_loss = (fixed_alarm >= 0) & (fixed_alarm < data["target_frame"])
    opportunity = {
        "postpulse_eligible_2_5": available,
        "tactile_distinct_2_5": distinct,
        "earlier_than_fixed": distinct & fixed_before_loss[:, None] & (ALARM_FRAMES < fixed_alarm[:, None]),
        "coverage_when_fixed_no_pre_loss_alarm": distinct & ~fixed_before_loss[:, None],
    }
    for result in results.values():
        idx = np.arange(len(fixed_alarm))
        frame = result["alarm_frame"]
        for key in OPPORTUNITIES[1:]:
            label = "tactile_distinct_postpulse_hit_2_5" if key == "tactile_distinct_2_5" else key
            result[label] = result["alarm"] & opportunity[key][idx, frame]
    return crossings, results, opportunity


def summarize(data, results, opportunity, mask):
    target = data["target_frame"] >= 0
    eligible = data["target_eligible"]
    control = data["scenario"] == "control"
    first_offset = data["first_postpulse_loss"] - data["pulse_start"]
    report = {
        "episodes": int(mask.sum()), "controls": int((mask & control).sum()),
        "target_events": int((mask & target).sum()), "target_eligible_events": int((mask & eligible).sum()),
        "first_postpulse_loss_through_p_plus_16": int((mask & (first_offset >= 1)
                                                      & (first_offset <= SENSITIVITY_WINDOW)).sum()),
        "opportunity_episodes": {key: int((mask & flag.any(axis=1)).sum()) for key, flag in opportunity.items()},
        "methods": {},
    }
    for method, result in results.items():
        out = {metric: int((mask & result[metric]).sum()) for metric in METRICS}
        out["postpulse_warning_2_5_rate_of_target_events"] = (
            out["hit_postpulse_2_5"] / report["target_events"] if report["target_events"] else None)
        fixed = results[FIXED]
        for metric in ("hit_1_5", "hit_postpulse_2_5"):
            shared = mask & fixed[metric] & result[metric]
            delta = result["target_lead"][shared] - fixed["target_lead"][shared]
            out[f"paired_lead_{metric}"] = {
                "n": len(delta), "median_frames": float(np.median(delta)) if len(delta) else None,
                "earlier": int((delta > 0).sum()), "same": int((delta == 0).sum()), "later": int((delta < 0).sum()),
            }
        report["methods"][method] = out
    return report


def export_split(split, data, crossings, results, opportunity, episodes, frames):
    for i, seed in enumerate(data["seed"]):
        start = int(data["pulse_start"][i])
        target = int(data["target_frame"][i])
        row_id = (split, seed, data["friction"][i], data["scenario"][i], start)
        for method, result in results.items():
            first = int(result["alarm_frame"][i])
            phase = "" if first < 0 else "pre" if first < start else "at" if first == start else "post"
            lead = target - first if min(first, target) >= 0 else ""
            episodes.writerow([*row_id, field_or_blank(data["first_postpulse_loss"][i]), field_or_blank(target),
                               int(data["target_eligible"][i]), method, field_or_blank(first), phase, lead,
                               *(int(result[key][i]) for key in METRICS),
                               *(int(flag[i].any()) for flag in opportunity.values())])
        for frame in LABEL_FRAMES:
            action_exists = frame < STEPS
            fields = [
                *row_id, frame, data["time_s"][i, frame], data["counts"][i, frame], int(data["onsets"][i, frame]),
                data["touch_difference"][i, frame], *data["contact_force"][i, frame],
                *(data["applied_world"][i, frame] if action_exists else ("", "", "")),
                int(data["gate"][i, frame]) if action_exists else "",
                int(data["eligible"][i, frame]) if action_exists else "",
                int(data["future_loss"][i, frame]) if action_exists and frame + HORIZON + LOSS_SAMPLES - 1 <= STEPS else "",
                *(int(flag[i, frame]) if action_exists else "" for flag in opportunity.values()),
            ]
            for method in METHODS:
                score = data[method][i, frame] if action_exists else np.nan
                fields.extend((score if np.isfinite(score) else "",
                               int(crossings[method][i, frame]) if action_exists else "",
                               int(results[method]["alarm_frame"][i] == frame)))
            frames.writerow(fields)


def plot_report(path, report):
    figure = Figure(figsize=(10, 4), layout="constrained")
    opportunity, alerts = figure.subplots(1, 2)
    scenarios = ("abrupt", "ramp")
    keys = ("target_events", "postpulse_eligible_2_5", "tactile_distinct_2_5", "earlier_than_fixed",
            "coverage_when_fixed_no_pre_loss_alarm")
    colors = ("#64748b", "#60a5fa", "#2563eb", "#0f766e", "#22c55e")
    names = ("Pérdida p+1…12", "Ventana causal", "Tacto distinto", "Antes de Δv", "Sin aviso previo Δv")
    cells = report["by_condition"]
    x = np.arange(len(keys))
    for j, scenario in enumerate(scenarios):
        datum = cells[scenario]
        values = {**datum, **datum["opportunity_episodes"]}
        opportunity.bar(x + (j - .5) * .32, [values[key] for key in keys], width=.32,
                        color=colors, alpha=1 if j else .42, label=scenario)
        out = datum["methods"]
        alerts.bar(np.arange(len(METHODS)) + (j - .5) * .32,
                   [out[method]["hit_postpulse_2_5"] for method in METHODS], width=.32,
                   color=("#2563eb", "#a16207"), alpha=1 if j else .42, label=scenario)
    opportunity.set_xticks(x, names, rotation=23, ha="right")
    alerts.set_xticks(np.arange(len(METHODS)), ("Δv fijo", "Descarga"))
    for axis, title in ((opportunity, "Pérdidas y oportunidades"), (alerts, "Primer aviso postpulso, margen 2–5")):
        axis.set_title(title)
        axis.set_ylabel("Episodios")
        axis.legend()
    figure.savefig(path, dpi=160)


def archived_smoke(source, prior, drive):
    """Replay exactly one historical abrupt episode and compare its stored trace."""
    seed, coefficient, case = 2900, 1., "upward"
    env = gym.make(ENV_ID)
    try:
        raw = env.unwrapped
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        actuators = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
        reset_scene = matched_reset(raw.model, coefficient)
        controller = partial(GripController, variant="nominal", scorer=FIXED, threshold=FIXED_THRESHOLD)
        start = evaluation_start(seed)
        pulse = Pulse(**prior["pulse_config"][case])
        run, agent, _ = run_episode(env, seed, hold, "regrasp", drive, sensor_groups(raw), actuators, start,
                                     pulse, controller=controller, reset_scene=reset_scene)
        path = source / f"mu-{coefficient:.2f}" / "traces" / f"{seed}-{case}-nominal.npz"
        with np.load(path) as old:
            counts, onsets = support_events(run.contact_forces)
            expected = dict(time_s=run.time, observation=run.states, cube_pose=run.poses,
                            cube_position_palm_m=run.motion.cube_in_palm_m, contact_force_n=run.contact_forces,
                            applied_force_world_n=run.applied_force[:, None] * np.asarray(pulse.direction),
                            executed_action=run.actions, eligible_gate=agent.gates,
                            velocity_change_m_s=agent.velocity_changes, supporting_fingers=counts,
                            support_loss_onset=onsets)
            for field, value in expected.items():
                reference = old[field][:len(value)]
                np.testing.assert_array_equal(value, reference, err_msg=field)
            print(f"Archived abrupt trajectory matched exactly in {len(expected)} fields: {path}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/grip-comparison-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/gradual-alarm-pilot-v1"))
    parser.add_argument("--archived-smoke", action="store_true", help="Replay one archived abrupt episode and exit")
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    prior = read_json(args.source / "protocol.json")
    assert prior["detector"]["threshold"] == FIXED_THRESHOLD and prior["detector"]["scorer"] == FIXED
    drive = Drive(**prior["drive"])
    if args.archived_smoke:
        archived_smoke(args.source, prior, drive)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "environment": ENV_ID, "dependencies": {key: version(key) for key in (
            "gymnasium", "gymnasium-robotics", "mujoco", "numpy")},
        "source": str(args.source), "drive": prior["drive"], "seeds": SPLITS, "frictions": FRICTIONS,
        "pulse_profiles_n": PROFILES, "pulse_direction_world": DIRECTION, "same_disturbed_impulse_n_s": .64,
        "pulse_start": "evaluation_start(seed); first nonzero force on action p, after observing frame p",
        "nominal": "GripController variant=nominal, no intervention; matched_reset at each friction",
        "replay_policy": "First seed per split, friction and condition; matched prefixes for every perturbed episode",
        "step_s": STEP_S, "terminal_frame": STEPS, "horizon_frames": HORIZON,
        "stable_to_arm_frames": STABLE_SAMPLES,
        "loss_confirmation_frames_after_onset": LOSS_SAMPLES - 1, "support_threshold_n": SUPPORT_THRESHOLD_N,
        "target_window_frames": TARGET_WINDOW, "secondary_sensitivity_window_frames": SENSITIVITY_WINDOW,
        "methods": METHODS, "fixed_velocity_change_threshold_m_s": FIXED_THRESHOLD,
        "unloading_history_frames": TACTILE_HISTORY,
        "alarm": "One first eligible threshold crossing. No pulse phase or counterfactual data in the alarm rule.",
        "eligibility": "Causal nominal gate, complete prediction horizon and loss confirmation window",
        "false_alarm": "Alarm with no physical support-loss onset in the next 1–5 frames",
        "target": "First confirmed physical loss strictly after pulse through p+12 in a perturbed episode",
        "opportunity": "Eligible postpulse frame 2–5 before target with maximum tactile channel difference from matched control >=0.01 N; earlier than the first fixed alarm if it preceded loss",
        "diagnostic_tactile_difference_floor_n": TOUCH_DIFFERENCE_N,
        "development_calibration": ["Global false and control alarm ceilings match fixed Δv counts",
                                    "maximize strictly postpulse target hits with 2–5 frame lead",
                                    "maximize all target hits with 2–5 frame lead", "minimize false alarms",
                                    "highest threshold; no alarm is represented by null"],
    })
    summary = {}
    ids = ("split", "seed", "friction", "condition", "pulse_start")
    with (args.output / "episodes.csv").open("w", encoding="utf-8", newline="") as file, gzip.open(
        args.output / "frames.csv.gz", "wt", encoding="utf-8", newline=""
    ) as compressed:
        episodes, frames = csv.writer(file), csv.writer(compressed)
        episodes.writerow([*ids, "first_postpulse_loss", "target_frame", "target_eligible", "method", "alarm_frame",
                           "phase", "lead_frames", *METRICS, *(f"opportunity_{name}" for name in OPPORTUNITIES)])
        frames.writerow([*ids, "frame", "time_s", "supporting_fingers", "support_loss_onset", "max_touch_difference_n",
                         *(f"contact_force_{digit}_n" for digit in CONTACT_GROUPS), "applied_x_n", "applied_y_n",
                         "applied_z_n", "gate", "eligible", "loss_next_1_5",
                         *(f"opportunity_{name}" for name in OPPORTUNITIES),
                         *(f"{method}_{suffix}" for method in METHODS for suffix in ("score", "crossing", "alarm"))])
        for split, seeds in SPLITS.items():
            data, groups, audit = simulate_split(seeds, drive)
            compute_unloading(data, groups)
            if split == "development":
                frozen = freeze_thresholds(data)
                write_json(args.output / "thresholds-before-test.json", frozen)
                print(f"Thresholds frozen before evaluating seeds {SPLITS['evaluation'][0]}–{SPLITS['evaluation'][-1]}",
                      flush=True)
            thresholds = read_json(args.output / "thresholds-before-test.json")["thresholds"]
            crossings, results, opportunity = score_decisions(data, thresholds)
            export_split(split, data, crossings, results, opportunity, episodes, frames)
            case_masks = {case: data["scenario"] == case for case in PROFILES}
            mu_masks = {f"{mu:.2f}": data["friction"] == mu for mu in FRICTIONS}
            partial_summary = partial(summarize, data, results, opportunity)
            summary[split] = {
                "audit": audit, "overall": partial_summary(np.ones(len(data["seed"]), dtype=bool)),
                "by_condition": {case: partial_summary(mask) for case, mask in case_masks.items()},
                "by_friction": {mu: partial_summary(mask) for mu, mask in mu_masks.items()},
                "by_condition_friction": {case: {mu: partial_summary(case_mask & mu_mask)
                                                for mu, mu_mask in mu_masks.items()}
                                          for case, case_mask in case_masks.items()},
            }
    write_json(args.output / "summary.json", summary)
    plot_report(args.output / "gradual-alarm-pilot.png", summary["evaluation"])
    print(f"Completed pilot: {args.output}", flush=True)


if __name__ == "__main__":
    main()
