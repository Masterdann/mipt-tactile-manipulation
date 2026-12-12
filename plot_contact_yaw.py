"""Plot the tactile finger-selection comparison and an illustrative trajectory."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from record_rollout import SUPPORT_THRESHOLD_N
from run_closed_loop import TARGET_DEG, TARGET_TOLERANCE_DEG
from run_contact_yaw import ADAPTIVE, BASELINE, FIXED
from run_recovery_lead import bootstrap_effect
from run_pause_regrasp import CASES


METHODS = (BASELINE, FIXED, ADAPTIVE)
LABELS = {BASELINE: "Meñique fijo", FIXED: "Meñique + anular fijo", ADAPTIVE: "Meñique + dedo por tacto"}
COLORS = dict(zip(METHODS, ("#59636d", "#aa5c11", "#127963")))
DIGITS = ("ff", "mf", "rf")
DIGIT_LABELS = ("Índice", "Medio", "Anular")


def plot_summary(output, summary):
    fig = Figure(figsize=(10.7, 4.2), layout="constrained")
    error, support = fig.subplots(1, 2)
    coefficients = summary["by_coefficient"]
    positions = np.arange(len(coefficients))
    for index, name in enumerate(METHODS):
        values = [entry["outcomes"][name]["by_case"]["outward"]["mean_final_yaw_error_deg"]
                  for entry in coefficients.values()]
        error.bar(positions + (index - 1) * .24, values, width=.23, color=COLORS[name], label=LABELS[name])
    error.set_xticks(positions, [label.replace(".", ",") for label in coefficients])
    error.set_xlabel("Fricción del cubo")
    error.set_ylabel("Error angular final medio (°)")
    error.set_ylim(0, error.get_ylim()[1] * 1.21)
    error.legend(frameon=False, loc="upper left")
    error.set_title("Pulso hacia fuera")
    report = summary["overall"]["selection_metrics"]
    rate = []
    for name in (FIXED, ADAPTIVE):
        group = report[name]["outward"]
        count = group["finger_assist_frames"]
        rate.append(group["selected_real_support_frames"] / count if count else 0.)
    bars = support.bar([0, 1], rate, width=.64, color=[COLORS[FIXED], COLORS[ADAPTIVE]])
    support.bar_label(bars, labels=[f"{100 * value:.1f} %".replace(".", ",") for value in rate], padding=5)
    support.set_xticks([0, 1], [LABELS[FIXED], LABELS[ADAPTIVE]], rotation=8, ha="right")
    support.yaxis.set_major_formatter(PercentFormatter(1))
    support.set_ylim(0, min(1., max(.015, max(rate) * 1.48)))
    support.set_ylabel("Cuadros de corrección con apoyo real del dedo")
    support.set_title("Pulso hacia fuera")
    for axis in (error, support):
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Selección del dedo de corrección después de la rampa")
    fig.savefig(output / "contact-yaw-results.png", dpi=160)


def choose_example(output, summary):
    candidates = []
    for coefficient in summary["by_coefficient"]:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["method"]): row for row in csv.DictReader(file) if row["condition"] == "outward"}
        for seed, method in table:
            if method != BASELINE:
                continue
            rows = {method: table[seed, method] for method in METHODS}
            fixed, chosen = rows[BASELINE], rows[ADAPTIVE]
            if any(row["dropped"] == "True" for row in rows.values()) or not fixed["ramp_completion_frame"]:
                continue
            gain = float(fixed["final_yaw_error_deg"]) - float(chosen["final_yaw_error_deg"])
            rank = (chosen["recovery_and_goal"] == "True" and fixed["recovery_and_goal"] == "False",
                    int(chosen["finger_assist_frames"]) > 0,
                    float(fixed["final_yaw_error_deg"]) <= 45, gain)
            candidates.append((rank, (coefficient, folder, rows)))
    return max(candidates, key=lambda value: value[0])[1] if candidates else None


def compare_to_fixed(output, coefficients):
    groups = {case: [] for case in CASES}
    flags = ("dropped", "goal_reached", "recovered_by_deadline", "recovery_and_goal")
    for coefficient in coefficients:
        path = output / f"mu-{coefficient}" / "episodes.csv"
        with path.open(newline="", encoding="utf-8") as file:
            table = {}
            for row in csv.DictReader(file):
                typed = {"seed": int(row["seed"]), "final_yaw_error_deg": float(row["final_yaw_error_deg"]),
                         **{name: row[name] == "True" for name in flags}}
                table[row["seed"], row["condition"], row["method"]] = typed
        for seed, case, method in table:
            if method == ADAPTIVE:
                groups[case].append((table[seed, case, ADAPTIVE], table[seed, case, FIXED]))
    groups["disturbed"] = [pair for case in CASES[1:] for pair in groups[case]]
    return {case: {name: bootstrap_effect(group, name) for name in (*flags, "final_yaw_error_deg")}
            for case, group in groups.items()}


def plot_example(output, example):
    coefficient, folder, rows = example
    equivalent = rows[BASELINE]
    start, duration = int(equivalent["pulse_start_action"]), int(equivalent["pulse_duration_steps"])
    end_ramp = int(equivalent["ramp_completion_frame"])
    fig = Figure(figsize=(10.5, 9.0), layout="constrained")
    yaw, selected, force, hands = axes = fig.subplots(4, 1, sharex=True)
    for name, row in rows.items():
        color, label = COLORS[name], LABELS[name]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            yaw.plot(frame, data["yaw_deg"], color=color, label=label, lw=1.6)
            hands.step(frame, data["supporting_fingers"], where="post", color=color, lw=1.5)
            if name != BASELINE:
                digits = data["selected_finger"]
                codes = np.array([DIGITS.index(digit) + 1 if digit else 0 for digit in digits])
                selected.step(frame, codes, where="post", color=color, lw=1.6)
                force.plot(frame, data["selected_finger_contact_n"], color=color, lw=1.5,
                           label="Contacto con el cubo" if name == ADAPTIVE else None)
                if name == ADAPTIVE:
                    force.plot(frame, data["selected_finger_tactile_n"], color=color, lw=1.4, linestyle="--",
                               label="Carga táctil del dedo elegido")
    yaw.axhspan(TARGET_DEG - TARGET_TOLERANCE_DEG, TARGET_DEG + TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    yaw.set_ylabel("Giro relativo (°)")
    yaw.legend(frameon=False, loc="best", ncols=3)
    selected.set_yticks(range(4), ["Sin refuerzo", *DIGIT_LABELS])
    selected.set_ylabel("Dedo elegido")
    force.axhline(SUPPORT_THRESHOLD_N, color=".45", linestyle=":", linewidth=1)
    force.set_ylabel("Fuerza en el\ndedo elegido (N)")
    force.set_ylim(bottom=0)
    force.legend(frameon=False, loc="best")
    hands.set_ylabel("Dedos en apoyo")
    hands.yaxis.set_major_locator(MaxNLocator(integer=True))
    hands.set_xlabel("Fotograma  ·  40 ms por paso")
    for axis in axes:
        axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.4)
        axis.axvline(end_ramp, linestyle="--", color=".45", linewidth=1)
        axis.set_xlim(max(13, start - 8), frame[-1])
        axis.grid(axis="y", alpha=.2)
    mu = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {equivalent['seed']} · pulso hacia fuera · fricción {mu}\n"
                 f"Pulso sombreado en beige · Rampa completa en el cuadro {end_ramp}")
    fig.savefig(output / "contact-yaw-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    plot_summary(args.run, summary)
    paired = compare_to_fixed(args.run, summary["by_coefficient"])
    (args.run / "paired-tactile-vs-fixed.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
    example = choose_example(args.run, summary)
    if example is not None:
        plot_example(args.run, example)
        coefficient, _, rows = example
        (args.run / "example.json").write_text(json.dumps({"coefficient": coefficient, "rows": rows}, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
