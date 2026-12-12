"""Plot actual support and drop onset, aligned to the shared alarm."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from record_rollout import MIN_SUPPORTING_FINGERS
from run_closed_loop import DROP_DEPTH_M, RECOVERY_STEPS
from run_pause_boost import CURRENT, DIRECTED, FIXED, METHODS
from run_pause_regrasp import STEPS
from tune_turning_a import write_json


CASES = {"outward": "Pulso hacia fuera", "upward": "Pulso ascendente"}
LABELS = {CURRENT: "Reajuste actual", FIXED: "Refuerzo en dedo opuesto", DIRECTED: "Refuerzo dirigido"}
COLORS = {CURRENT: "#434f68", FIXED: "#9b4c04", DIRECTED: "#00786e"}
STYLES = {CURRENT: "-", FIXED: "--", DIRECTED: "-"}
LEAD, FOLLOW = 4, 54
FRAME_MS = 40


def load_by_level(output):
    groups = {}
    for folder in sorted(output.glob("mu-*")):
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            groups[folder] = {(row["seed"], row["condition"], row["method"]): row for row in csv.DictReader(file)}
    return groups


def aligned_by_alarm(levels):
    offsets = np.arange(-LEAD, FOLLOW + 1)
    results = {(scope, name): np.zeros((len(offsets), 4), dtype=int) for scope in CASES for name in METHODS}
    for folder, table in levels.items():
        alarm_frames = {key: int(row["first_alarm_frame"]) for key, row in table.items()
                        if key[1] in CASES and row["first_alarm_frame"] and
                        LEAD <= int(row["first_alarm_frame"]) <= STEPS - FOLLOW}
        with gzip.open(folder / "frames.csv.gz", "rt", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = row["seed"], row["condition"], row["method"]
                onset = alarm_frames.get(key)
                if onset is None:
                    continue
                offset = int(row["frame"]) - onset
                if -LEAD <= offset <= FOLLOW:
                    count = int(row["supporting_fingers"])
                    results[key[1:]][offset + LEAD] += (1, count, count < MIN_SUPPORTING_FINGERS,
                                                        row["has_dropped"] == "True")
    return offsets, results


def plot_cohort(output, aligned):
    offsets, results = aligned
    fig = Figure(figsize=(10.2, 6.4), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    for column, (case, label) in enumerate(CASES.items()):
        arms = [results[case, name] for name in METHODS]
        if not arms[0][0, 0]:
            continue
        for arm in arms:
            np.testing.assert_array_equal(arm[:, 0], np.full(len(offsets), arms[0][0, 0]))
        axes[0, column].set_title(f"{label} · {arms[0][0, 0]} alarmas por variante")
        for name in (CURRENT, DIRECTED, FIXED):
            arm = results[case, name]
            for axis, key in zip(axes[:, column], (2, 3)):
                axis.step(FRAME_MS * offsets, 100 * arm[:, key] / arm[:, 0], where="post", color=COLORS[name],
                          linestyle=STYLES[name], lw=1.6, label=LABELS[name])
        for axis in axes[:, column]:
            axis.axvspan(0, FRAME_MS * 3, color="#ecdcc5", alpha=.48)
            axis.axvline(RECOVERY_STEPS * FRAME_MS, linestyle=":", color=".44")
            axis.set_ylim(bottom=0)
            axis.grid(axis="y", alpha=.2)
        axes[1, column].set_xlabel("Tiempo desde la alarma (ms)")
    axes[0, 0].set_ylabel("Con menos de dos apoyos (%)")
    axes[1, 0].set_ylabel("Caídas acumuladas desde el inicio (%)")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    axes[1, 1].legend([legend[LABELS[name]] for name in METHODS], [LABELS[name] for name in METHODS],
                      frameon=False, loc="best", fontsize=9)
    fig.suptitle("Agarre y caídas cuadro por cuadro · refuerzo sombreado en beige")
    fig.savefig(output / "pause-boost-by-frame.png", dpi=160)
    with (output / "alarm-aligned-frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("condition", "method", "frame_from_alarm", "ms_from_alarm", "episodes", "total_supporting_fingers",
                         "episodes_with_low_support", "episodes_at_or_after_first_drop_onset"))
        for (case, name), arm in results.items():
            for offset, row in zip(offsets, arm):
                writer.writerow((case, name, offset, offset * FRAME_MS, *row))


def choose_examples(levels):
    examples = {}
    for folder, table in levels.items():
        for (seed, case, method), row in table.items():
            if case not in CASES or method != DIRECTED or not row["first_alarm_frame"]:
                continue
            current = table[seed, case, CURRENT]
            pair = {name: table[seed, case, name] for name in METHODS}
            low_delta = int(current["low_support_frames_after_alarm"]) - int(row["low_support_frames_after_alarm"])
            placement = row["pause_boost_digit"] != pair[FIXED]["pause_boost_digit"]
            yaw_delta = float(current["final_yaw_error_deg"]) - float(row["final_yaw_error_deg"])
            value = (folder, pair)
            key = "grip_contrast"
            if current["dropped"] == "True" and row["dropped"] == "False":
                key = "drop_avoided"
            elif current["dropped"] == "False" and row["dropped"] == "True":
                key = "new_drop"
            rank = (placement, abs(low_delta), abs(yaw_delta))
            if key not in examples or rank > examples[key][0]:
                examples[key] = rank, value
    found = {name: value for name, (_, value) in examples.items()}
    if len(found) > 1:
        found.pop("grip_contrast", None)
    return found


def plot_example(output, label, folder, group):
    reference = group[CURRENT]
    alarm, start, duration = (int(reference[field]) for field in
                              ("first_alarm_frame", "pulse_start_action", "pulse_duration_steps"))
    fig = Figure(figsize=(10.2, 7.8), layout="constrained")
    support, height, boost, ramp = axes = fig.subplots(4, sharex=True)
    for name, row in group.items():
        with np.load(folder / row["trace"]) as data:
            frames = np.arange(len(data["time_s"]))
            style = {"color": COLORS[name], "lw": 1.65, "linestyle": STYLES[name]}
            support.step(frames, data["supporting_fingers"], where="post", label=LABELS[name], **style)
            height.plot(frames, data["height_above_palm_m"] * 100, **style)
            boost.step(frames, data["pause_boost_applied"], where="post", **style)
            ramp.step(frames, data["turn_scale"], where="post", **style)
            drops = np.flatnonzero(data["drop_started"])
            if drops.size:
                height.scatter(drops[0], data["height_above_palm_m"][drops[0]] * 100, color=COLORS[name], marker="x", zorder=5)
    height.axhline(-100 * DROP_DEPTH_M, lw=1, linestyle=":", color=".4")
    support.legend(frameon=False, loc="best", fontsize=9)
    support.yaxis.set_major_locator(MaxNLocator(integer=True))
    support.set_ylabel("Dedos en apoyo")
    height.set_ylabel("Altura del cubo\nrespecto a la palma (cm)")
    boost.set_ylabel("Refuerzo\nnormalizado")
    ramp.set_ylabel("Fracción del giro\nhabilitada")
    ramp.set_xlabel("Fotograma · 40 ms por paso")
    for axis in axes:
        axis.axvspan(start, start + duration, color="#d9dfea", alpha=.53)
        axis.axvspan(alarm, alarm + 3, color="#ecdcc5", alpha=.5)
        axis.axvline(alarm, color=".4", linestyle=":", lw=1)
        axis.set_xlim(max(0, min(start, alarm) - 6), len(frames) - 1)
        axis.grid(axis="y", alpha=.2)
    mu = reference["coefficient"].replace(".", ",")
    fig.suptitle(f"Semilla {reference['seed']} · {CASES[reference['condition']]} · fricción {mu}\n"
                 f"Pulso externo en gris · alarma en {alarm} · refuerzo en beige · primera caída con ×")
    filename = f"example-{label.replace('_', '-')}.png"
    fig.savefig(output / filename, dpi=160)
    return filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    levels = load_by_level(args.run)
    plot_cohort(args.run, aligned_by_alarm(levels))
    examples = {}
    for label, (folder, group) in choose_examples(levels).items():
        filename = plot_example(args.run, label, folder, group)
        examples[label] = {"plot": filename, "level": folder.name, "rows": group}
    write_json(args.run / "examples.json", examples)


if __name__ == "__main__":
    main()
