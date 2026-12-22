"""Rebuild both tactile decisions and audit paired outcomes from the raw traces."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from analyze_stable_support_frames import read_table, sensor_channels, trace_path, write_table
from record_rollout import STABLE_SAMPLES, TOUCH_CHANNELS
from tune_turning_a import write_json


ARMS = {
    "continue": ("Seguir girando", "#475569"),
    "intervene": ("Reajustar siempre", "#2563eb"),
    "strict": ("Regla estricta", "#a14b1d"),
    "selective": ("Tolerar un cuadro", "#0f766e"),
}
MEASURES = ("confirmed_drop", "stable_at_frame")
HORIZON = 40


def reconstruct_arms(pair, trace, groups, rule):
    a = pair["first_alarm_frame"]
    if not a:
        assert pair["stable_gate_allows_omission"] == pair["gap_gate_allows_omission"] == ""
        return "continue", "continue"
    a = int(a)
    history_frames = int(rule["prior_frames"])
    tactile = trace["observation"][a - history_frames:a + 1, -TOUCH_CHANNELS:]
    peaks = np.array([[max(sensor_row[channels]) for channels in groups] for sensor_row in tactile])
    load = min(map(sum, peaks[:-1]))
    active = peaks >= rule["support_floor_n"]
    strict_fingers = sum(all(finger) for finger in active.T)
    gap_fingers = sum(finger[-1] and sum(finger[:-1]) >= history_frames - rule["max_pre_alarm_gap_frames"]
                      for finger in active.T)
    np.testing.assert_allclose(load, float(pair["stable_gate_history_min_load_n"]), rtol=0, atol=1e-12)
    assert strict_fingers == int(pair["stable_gate_persistent_fingers"])
    assert gap_fingers == int(pair["gap_gate_persistent_fingers"])
    strict = load >= rule["min_sum_of_digit_peaks_n"] and strict_fingers >= rule["persistent_fingers"]
    candidate = load >= rule["min_sum_of_digit_peaks_n"] and gap_fingers >= rule["persistent_fingers"]
    assert strict == (pair["stable_gate_allows_omission"] == "True")
    assert candidate == (pair["gap_gate_allows_omission"] == "True")
    return ("continue" if strict else "intervene"), ("continue" if candidate else "intervene")


def verify_case(source, pair, groups, rule, deadline):
    p = int(pair["pulse_start_action"])
    alarm = [int(pair["first_alarm_frame"])] if pair["first_alarm_frame"] else []
    traces, terminal, stability = {}, {}, {}
    for arm in ("continue", "intervene", "selective"):
        with np.load(trace_path(source, pair, arm)) as trace:
            assert np.flatnonzero(trace["alarm"]).tolist() == alarm
            if arm == "continue":
                strict, candidate = reconstruct_arms(pair, trace, groups, rule)
                assert strict == pair["strict_selected_arm"] and candidate == pair["selected_arm"]
            flags = trace["drop_confirmed_at_frame"]
            stable = np.convolve(trace["stable_grasp"].astype(int), np.ones(STABLE_SAMPLES, dtype=int),
                                 mode="full")[:len(flags)] == STABLE_SAMPLES
            stable &= ~trace["has_dropped"]
            terminal[arm] = bool(flags[-1])
            stability[arm] = bool(stable[p + deadline])
            assert terminal[arm] == (pair[f"dropped_{arm}"] == "True")
            assert stability[arm] == (pair[f"recovered_by_deadline_{arm}"] == "True")
            traces[arm] = np.stack((flags[p:p + HORIZON + 1], stable[p:p + HORIZON + 1]))
    traces["strict"], terminal["strict"], stability["strict"] = traces[strict], terminal[strict], stability[strict]
    np.testing.assert_array_equal(traces["selective"], traces[candidate])
    assert terminal["strict"] == (pair["dropped_strict"] == "True")
    assert stability["strict"] == (pair["recovered_by_deadline_strict"] == "True")
    extra = strict == "intervene" and candidate == "continue"
    assert extra == (pair["additional_omission"] == "True")
    return traces, terminal, stability, extra


def plot(rows, output, deadline, step, counts):
    fig = Figure(figsize=(10.5, 6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    for column, (cohort, title) in enumerate((
        ("perturbed", "Todos los ensayos perturbados"), ("extra", "Solo omisiones añadidas"),
    )):
        axes[0, column].set_title(f"{title} · {counts[cohort]} ensayos")
        for i, measure in enumerate(MEASURES):
            ax = axes[i, column]
            for arm, (name, color) in ARMS.items():
                subset = [r for r in rows if (r["cohort"], r["measure"], r["arm"]) == (cohort, measure, arm)]
                if subset:
                    ax.step([r["time_after_pulse_s"] for r in subset], [100 * r["rate"] for r in subset],
                            where="post", label=name, color=color, linestyle="--" if arm in {"continue", "strict"} else "-")
            ax.axvline(deadline * step, linewidth=1, color="0.5", linestyle=":")
            ax.grid(axis="y", alpha=.2)
        axes[1, column].set_xlabel("Tiempo desde el pulso (s)")
    axes[0, 0].set_ylabel("Caídas confirmadas (%)")
    axes[1, 0].set_ylabel("Apoyo estable (%)")
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(0, 103)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.savefig(output / "drop-stability-by-frame.png", dpi=165)


def evaluate(source, output):
    protocol = json.loads((source / "protocol.json").read_text())
    report = json.loads((source / "summary.json").read_text())["gap_validation"]["perturbed"]
    pairs = read_table(source / "comparisons.csv")
    keys = [(int(pair["seed"]), float(pair["friction"]), pair["condition"]) for pair in pairs]
    expected = {(seed, mu, profile) for seed in protocol["seeds"] for mu in protocol["frictions"]
                for profile in protocol["pulse_profiles_n"]}
    assert set(keys) == expected and len(keys) == len(expected)
    groups = sensor_channels(protocol["environment"])
    deadline, step = protocol["primary"]["horizon_frames"], protocol["step_s"]
    counts = defaultdict(int)
    accumulated = defaultdict(lambda: np.zeros((len(MEASURES), HORIZON + 1), dtype=int))
    terminal_drops = defaultdict(int)
    examples = []
    for pair in pairs:
        flags, dropped, stable, extra = verify_case(source, pair, groups, protocol["selection"], deadline)
        if pair["condition"] == "control":
            continue
        cohorts = ["perturbed"]
        if extra:
            cohorts.append("extra")
            examples.append({**pair, "strict_stable": stable["strict"], "candidate_stable": stable["selective"]})
        for cohort in cohorts:
            counts[cohort] += 1
            for arm in ARMS:
                accumulated[cohort, arm] += flags[arm]
                terminal_drops[cohort, arm] += dropped[arm]
    assert counts["extra"] == report["additional_omissions"]
    assert {arm: terminal_drops["perturbed", arm] for arm in ARMS} == report["dropped"]["counts"]
    assert {arm: int(accumulated["perturbed", arm][1, deadline]) for arm in ARMS} == report["recovered_by_deadline"]["counts"]
    rows = []
    for (cohort, arm), series in accumulated.items():
        for measure, values in zip(MEASURES, series):
            rows.extend(dict(cohort=cohort, arm=arm, measure=measure, frame_after_pulse=i, time_after_pulse_s=i * step,
                             count=int(value), trials=counts[cohort], rate=float(value / counts[cohort]))
                        for i, value in enumerate(values))
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "by-frame.csv", rows)
    if examples:
        write_table(output / "additional-omissions.csv", examples)
    plot(rows, output, deadline, step, counts)
    write_json(output / "summary.json", {
        "triplets_verified": len(pairs), "cohort_counts": dict(counts),
        "confirmed_drops_p40": {arm: int(accumulated["perturbed", arm][0, HORIZON]) for arm in ARMS},
        "stability_p12_among_additional_omissions": {arm: int(accumulated["extra", arm][1, deadline]) for arm in ARMS},
    })
    print(f"Audited {len(pairs)} first-alarm comparisons and saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/support-gap-gate-v1"))
    args = parser.parse_args()
    evaluate(args.source, args.source / "frame-diagnostics")
