"""Describe zero-unloading alarms using archived trajectories without fitting a rule."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from collect_offline import sensor_groups
from record_rollout import ENV_ID, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS
from run_detector_fusion import TACTILE_HISTORY, tactile_unloading
from run_gradual_alarm_pilot import STEP_S
from run_pause_regrasp import ACTUATORS, write_rows
from tune_turning_a import write_json

OFFSETS = tuple(range(-5, 1))
FEATURES = (
    "delta_v_m_s", "relative_speed_m_s", "palm_z_velocity_m_s", "world_z_velocity_relative_m_s",
    "palm_x_m", "palm_y_m", "palm_z_m", "world_z_relative_m", "estimated_supports",
    "touch_total_n", "digit_peak_sum_n", "top_two_digit_peak_sum_n", "top_two_change_from_prior_n", "top_two_change_from_prior_fraction",
    "max_digit_unloading_ratio", "max_digit_loading_n",
)
FIGURE_FIELDS = (
    ("delta_v_m_s", "Δv (m/s)"),
    ("palm_z_velocity_m_s", "Velocidad relativa en z de palma (m/s)"),
    ("world_z_relative_m", "Altura sobre la palma en eje del mundo (m)"),
    ("digit_peak_sum_n", "Suma de picos por dedo (N)"),
    ("estimated_supports", "Dedos con apoyo estimado"),
    ("top_two_change_from_prior_n", "Cambio de carga de los dos picos (N)"),
)
PRIMARY = ("rescue_lost", "continued_and_survived")
ARCHIVE_STATES = (
    "time_s", "observation", "cube_pose", "cube_position_palm_m", "height_above_palm_m",
    "palm_quat", "cube_quat", "contact_force_n", "finger_tangential_speed_m_s",
)
ARCHIVE_DECISIONS = ("trigger_score", "eligible_gate", "alarm", "velocity_change_m_s")


def is_true(row, name):
    return row[name] == "True"


def cohort(row):
    if is_true(row, "rescue_lost"):
        assert row["condition"] != "control" and float(row["unloading_ratio"]) == 0.
        assert is_true(row, "maneuver_omitted")
        return "rescue_lost"
    if not row["unloading_ratio"] or float(row["unloading_ratio"]) != 0. or not is_true(row, "maneuver_omitted"):
        return None
    if row["condition"] == "control":
        return "no_pulse_control"
    if not is_true(row, "dropped_continue"):
        return "continued_and_survived"
    assert is_true(row, "dropped_intervene")
    return "both_dropped"


def verify_lost(base, case, intervention, selective, unpulsed, alarm, pulse):
    with np.load(intervention) as active, np.load(selective) as chosen:
        for name in (*ARCHIVE_STATES, *ARCHIVE_DECISIONS):
            np.testing.assert_array_equal(base[name][:alarm + 1], active[name][:alarm + 1], err_msg=name)
        for name in ("executed_action", "nominal_action"):
            np.testing.assert_array_equal(base[name][:alarm], active[name][:alarm], err_msg=name)
        for name in ("applied_force_world_n", "alarm"):
            np.testing.assert_array_equal(base[name], active[name], err_msg=name)
        assert base.files == chosen.files
        for name in base.files:
            np.testing.assert_array_equal(base[name], chosen[name], err_msg=name)
        assert base["drop_confirmed_at_frame"][-1] and not active["drop_confirmed_at_frame"][-1], case
    with np.load(unpulsed) as control:
        for name in ARCHIVE_STATES:
            np.testing.assert_array_equal(base[name][:pulse + 1], control[name][:pulse + 1], err_msg=name)
        np.testing.assert_array_equal(base["executed_action"][:pulse + 1], control["executed_action"][:pulse + 1])


def extract(source, row, kind, groups):
    alarm, pulse = int(row["first_alarm_frame"]), int(row["pulse_start_action"])
    friction, case, seed = float(row["friction"]), row["condition"], int(row["seed"])
    prefix = source / f"mu-{friction:.2f}" / "traces"
    stem = f"{seed}-{case}"
    with np.load(prefix / f"{stem}-continue.npz") as trace:
        if kind == "rescue_lost":
            verify_lost(trace, stem, prefix / f"{stem}-intervene.npz", prefix / f"{stem}-selective.npz",
                        prefix / f"{seed}-control-continue.npz", alarm, pulse)
        assert np.flatnonzero(trace["alarm"]).tolist() == [alarm]
        assert np.all(trace["executed_action"] == trace["nominal_action"])
        touch = trace["observation"][:alarm + 1, -TOUCH_CHANNELS:]
        peaks = np.stack([touch[:, groups[digit]].max(axis=1) for digit in ACTUATORS], axis=1)
        supports = (peaks >= SUPPORT_THRESHOLD_N).sum(axis=1)
        top_two = np.sort(peaks, axis=1)[:, -2:].sum(axis=1)
        position = trace["cube_position_palm_m"][:alarm + 1]
        height = trace["height_above_palm_m"][:alarm + 1]
        velocity = np.diff(position, axis=0, prepend=np.full((1, 3), np.nan)) / STEP_S
        height_velocity = np.diff(height, prepend=np.nan) / STEP_S
        delta_v = np.linalg.norm(np.diff(velocity, axis=0, prepend=np.full((1, 3), np.nan)), axis=1)
        delta_v_logged = trace["velocity_change_m_s"][:alarm + 1]
        np.testing.assert_allclose(delta_v, delta_v_logged, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(supports, trace["tactile_supporting_fingers"][:alarm + 1])
        assert int(row["estimated_supports"]) == supports[-1]
        assert delta_v_logged[-1] == float(row["delta_v_m_s"])
        assert float(tactile_unloading(peaks[-1], np.median(peaks[-4:-1], axis=0))) == 0.
        rows = []
        for offset in OFFSETS:
            index = alarm + offset
            prior = slice(index - TACTILE_HISTORY, index)
            baseline = float(np.median(top_two[prior]))
            change = float(top_two[index] - baseline)
            prior_peaks = np.median(peaks[prior], axis=0)
            rows.append(dict(
                cohort=kind, seed=seed, friction=friction, condition=case,
                alarm_frame=alarm, pulse_action=pulse if case != "control" else None,
                alarm_latency=alarm - pulse if case != "control" else None,
                frame=index, offset=offset, availability="pre_action_alarm" if offset == 0 else "strict_pre_alarm",
                pulse_influence_possible=(index > pulse) if case != "control" else None,
                delta_v_m_s=float(delta_v_logged[index]), relative_speed_m_s=float(np.linalg.norm(velocity[index])),
                palm_z_velocity_m_s=float(velocity[index, 2]), world_z_velocity_relative_m_s=float(height_velocity[index]),
                palm_x_m=float(position[index, 0]), palm_y_m=float(position[index, 1]), palm_z_m=float(position[index, 2]),
                world_z_relative_m=float(height[index]), estimated_supports=int(supports[index]),
                touch_total_n=float(touch[index].sum()), digit_peak_sum_n=float(peaks[index].sum()),
                top_two_digit_peak_sum_n=float(top_two[index]),
                top_two_change_from_prior_n=change,
                top_two_change_from_prior_fraction=change / baseline if baseline > 0 else None,
                max_digit_unloading_ratio=float(tactile_unloading(peaks[index], prior_peaks)),
                max_digit_loading_n=float(np.maximum(peaks[index] - prior_peaks, 0).max()),
                verified_physical_supports=int(trace["supporting_fingers"][index]),
                intervention_also_survived=not is_true(row, "dropped_intervene"),
                **{f"touch_peak_{digit}_n": float(peaks[index, d]) for d, digit in enumerate(ACTUATORS)},
                **{f"prior_touch_peak_{digit}_median_n": float(prior_peaks[d]) for d, digit in enumerate(ACTUATORS)},
            ))
    return rows


def distribution(values):
    if not values:
        return dict(n=0)
    low, q1, median, q3, high = map(float, np.quantile(values, [0, .25, .5, .75, 1]))
    return dict(n=len(values), minimum=low, q1=q1, median=median, q3=q3, maximum=high)


def summarize_frames(rows):
    reports = []
    for group in dict.fromkeys(row["cohort"] for row in rows):
        for offset in OFFSETS:
            relevant = [row for row in rows if row["cohort"] == group and row["offset"] == offset]
            for metric in FEATURES:
                values = [row[metric] for row in relevant if row[metric] is not None]
                stats = distribution(values)
                reports.append(dict(cohort=group, offset=offset, feature=metric, **{
                    key: stats.get(key) for key in ("n", "minimum", "q1", "median", "q3", "maximum")
                }))
    return reports


def rank_diagnostics(rows):
    references = [row for row in rows if row["cohort"] == PRIMARY[1]]
    losses = [row for row in rows if row["cohort"] == PRIMARY[0]]
    keys = ("condition", "friction", "alarm_latency")
    result = []
    for lost in losses:
        same_frame = [row for row in references if row["offset"] == lost["offset"]]
        for level, fields in (
            ("all", ()), ("profile", keys[:1]), ("profile_friction", keys[:2]), ("profile_friction_latency", keys),
            ("profile_friction_latency_pulse", (*keys, "pulse_action")),
        ):
            matched = [row for row in same_frame if all(row[k] == lost[k] for k in fields)]
            for metric in FEATURES:
                target = lost[metric]
                comparison = [row[metric] for row in matched if row[metric] is not None]
                less = sum(x < target for x in comparison) if target is not None else None
                equal = sum(x == target for x in comparison) if target is not None else None
                rank = (less + .5 * equal) / len(comparison) if comparison and target is not None else None
                stats = distribution(comparison)
                result.append({k: lost[k] for k in ("seed", *keys, "pulse_action", "alarm_frame", "offset", "pulse_influence_possible")} | dict(
                    match_level=level, feature=metric, lost_value=target, n=len(comparison), lower=less, tied=equal,
                    midrank_fraction=rank, **{f"ref_{k}": stats.get(k)
                                             for k in ("minimum", "q1", "median", "q3", "maximum")},
                ))
    return result


def plot(path, rows):
    fig = Figure(figsize=(13, 7), layout="constrained")
    ref = [row for row in rows if row["cohort"] == PRIMARY[1]]
    losses = [row for row in rows if row["cohort"] == PRIMARY[0]]
    for ax, (metric, label) in zip(fig.subplots(2, 3).flat, FIGURE_FIELDS):
        stats = [distribution([r[metric] for r in ref if r["offset"] == offset]) for offset in OFFSETS]
        ax.fill_between(OFFSETS, [r["q1"] for r in stats], [r["q3"] for r in stats],
                        color="#b4c6d9", alpha=.55, label="IQR de supervivientes")
        ax.plot(OFFSETS, [r["median"] for r in stats], color="#294b6d", label="Mediana de supervivientes")
        for i, seed in enumerate(dict.fromkeys(r["seed"] for r in losses)):
            values = [r[metric] for r in losses if r["seed"] == seed]
            ax.plot(OFFSETS, values, "o-", color="#b45309", alpha=.55, linewidth=1.1, markersize=3,
                    label="Rescates perdidos" if i == 0 else None)
        ax.axvline(-.5, color="#64748b", linestyle=":", linewidth=1)
        ax.set_xticks(OFFSETS, ["a−5", "a−4", "a−3", "a−2", "a−1", "a"])
        ax.set_ylabel(label)
    fig.axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Descarga cero · historial previo y cuadro de alarma antes de actuar")
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/selective-alarm-validation-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/zero-unloading-diagnostic-v1"))
    args = parser.parse_args()
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    try:
        groups = sensor_groups(env.unwrapped)
    finally:
        env.close()
    with (args.source / "pairs.csv").open(newline="", encoding="utf-8") as file:
        paired = [(kind, row) for row in csv.DictReader(file) if (kind := cohort(row)) is not None]
    counts = Counter(kind for kind, _ in paired)
    assert counts["rescue_lost"] == 6
    rows = [frame for kind, row in paired for frame in extract(args.source, row, kind, groups)]
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "frames.csv", rows)
    write_rows(args.output / "descriptive.csv", summarize_frames(rows))
    ranks = rank_diagnostics(rows)
    write_rows(args.output / "matched-ranks.csv", ranks)
    alarm_rows = [r for r in rows if r["offset"] == 0]
    strata = Counter((r["cohort"], r["condition"], r["friction"], r["alarm_latency"]) for r in alarm_rows)
    write_json(args.output / "summary.json", {
        "source": str(args.source), "counts": dict(counts),
        "continued_survivors_also_survive_intervention": sum(
            r["intervention_also_survived"] for r in alarm_rows if r["cohort"] == PRIMARY[1]
        ),
        "exact_matched_prefix_and_full_selected_replay": counts["rescue_lost"],
        "lost_strict_history_identical_to_unpulsed_control": sum(
            r["alarm_latency"] == 1 for r in alarm_rows if r["cohort"] == PRIMARY[0]
        ),
        "offsets": {"strict_pre_alarm": list(OFFSETS[:-1]), "alarm_available_before_action": 0},
        "strata": [dict(cohort=k[0], condition=k[1], friction=k[2], alarm_latency=k[3], n=v) for k, v in strata.items()],
        "measurement": {
            "pulse_action": "Timing used only for diagnostics; first possible influence is the following observation p+1",
            "digit_peak_sum_n": "Sum of the five digit peaks",
            "top_two_digit_peak_sum_n": "Sum of the two largest digit peaks across the five digits",
            "top_two_change_from_prior_n": "Current sum minus median over the three strictly previous sums",
            "verified_physical_supports": "MuJoCo contact-force verification; excluded from all candidate feature comparisons",
        },
    })
    plot(args.output / "zero-unloading-diagnostic.png", rows)
    print(dict(counts))


if __name__ == "__main__":
    main()
