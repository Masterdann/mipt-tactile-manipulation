"""Plot the measured support and yaw tradeoff for angular-pulse variants."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from run_closed_loop import TARGET_DEG, TARGET_TOLERANCE_DEG
from run_yaw_dose import BASELINE, CALIBRATED, COMBINED, GUARDED, METHODS, SHORT


LABELS = {BASELINE: "Meñique fijo", CALIBRATED: "Hasta 160 ms", SHORT: "Hasta 80 ms",
          GUARDED: "160 ms con otro apoyo", COMBINED: "80 ms con otro apoyo"}
COLORS = dict(zip(METHODS, ("#59636d", "#425a83", "#aa5c11", "#5a8340", "#127963")))


def plot_summary(output, summary):
    fig = Figure(figsize=(11.1, 4.6), layout="constrained")
    losses, angle = fig.subplots(1, 2)
    positions = np.arange(len(METHODS))
    values = [summary["overall"]["outcomes"][name]["by_case"]["outward"] for name in METHODS]
    for axis, key in ((losses, "losses"), (angle, "mean_final_yaw_error_deg")):
        scores = [value[key] for value in values]
        bars = axis.bar(positions, scores, width=.65, color=[COLORS[name] for name in METHODS])
        labels = [str(x) for x in scores] if key == "losses" else [f"{x:.2f}°".replace(".", ",") for x in scores]
        axis.bar_label(bars, labels=labels, padding=4)
        axis.set_xticks(positions, [LABELS[name] for name in METHODS], rotation=21, ha="right")
        axis.set_ylim(0, max(axis.get_ylim()[1] * 1.15, 1))
        axis.grid(axis="y", alpha=.2)
    losses.set_ylabel("Pérdidas de apoyo tras el pulso externo")
    losses.yaxis.set_major_locator(MaxNLocator(integer=True))
    angle.set_ylabel("Error angular final medio (°)")
    fig.suptitle(f"Corrección angular tras el pulso hacia fuera · {values[0]['episodes']} ensayos por variante")
    fig.savefig(output / "yaw-dose-results.png", dpi=160)


def choose_example(output, summary):
    alternatives = (SHORT, GUARDED, COMBINED)
    contenders = []
    for coefficient in summary["by_coefficient"]:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["method"]): row for row in csv.DictReader(file) if row["condition"] == "outward"}
        for seed, name in table:
            if name != CALIBRATED:
                continue
            reference = table[seed, CALIBRATED]
            if reference["dropped"] == "True" or not reference["ramp_completion_frame"] or reference["angular_pulses_started"] == "0":
                continue
            for other in alternatives:
                row = table[seed, other]
                if row["dropped"] == "True":
                    continue
                saved = int(reference["losses_after_pulse"]) - int(row["losses_after_pulse"])
                error = float(reference["final_yaw_error_deg"]) - float(row["final_yaw_error_deg"])
                rank = (saved > 0 and error >= 0, saved, error)
                contenders.append((rank, (coefficient, folder, {CALIBRATED: reference, other: row})))
    return max(contenders, key=lambda value: value[0])[1] if contenders else None


def plot_example(output, example):
    coefficient, folder, group = example
    reference = group[CALIBRATED]
    start, duration = int(reference["pulse_start_action"]), int(reference["pulse_duration_steps"])
    ramp = int(reference["ramp_completion_frame"])
    fig = Figure(figsize=(10.7, 8.5), layout="constrained")
    yaw, contact, correction, verified = axes = fig.subplots(4, 1, sharex=True)
    for name, row in group.items():
        color = COLORS[name]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            yaw.plot(frame, data["yaw_deg"], label=LABELS[name], color=color, lw=1.6)
            contact.step(frame, data["supporting_fingers"], where="post", color=color, lw=1.6)
            correction.step(frame, data["auxiliary_finger_command"], where="post", color=color, lw=1.6)
            verified.step(frame, data["verified_support_count"], where="post", color=color, lw=1.6)
            losses = np.flatnonzero(data["support_loss_onset"])
            contact.scatter(losses, data["supporting_fingers"][losses], marker="x", s=32, color=color, zorder=5)
    yaw.axhspan(TARGET_DEG - TARGET_TOLERANCE_DEG, TARGET_DEG + TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    yaw.set_ylabel("Giro relativo (°)")
    yaw.legend(frameon=False, loc="best")
    contact.set_ylabel("Dedos en apoyo real")
    contact.yaxis.set_major_locator(MaxNLocator(integer=True))
    correction.set_ylabel("Ajuste angular\nnormalizado")
    verified.set_ylabel("Apoyos estimados\ncon tacto y geometría")
    verified.set_xlabel("Fotograma  ·  40 ms por paso")
    verified.yaxis.set_major_locator(MaxNLocator(integer=True))
    for axis in axes:
        axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.4)
        axis.axvline(ramp, linestyle="--", color=".45", linewidth=1)
        axis.set_xlim(max(13, start - 8), frame[-1])
        axis.grid(axis="y", alpha=.2)
    mu = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {reference['seed']} · pulso hacia fuera · fricción {mu}\n"
                 f"Pulso externo en beige · Rampa completa en {ramp} · Pérdidas marcadas con ×")
    fig.savefig(output / "yaw-dose-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    plot_summary(args.run, summary)
    example = choose_example(args.run, summary)
    if example is not None:
        plot_example(args.run, example)
        coefficient, _, rows = example
        (args.run / "example.json").write_text(json.dumps({"coefficient": coefficient, "rows": rows}, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
