"""Visualize support classification and a matched geometric-selector trajectory."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from record_rollout import CONTACT_GROUPS, SUPPORT_THRESHOLD_N
from run_closed_loop import TARGET_DEG, TARGET_TOLERANCE_DEG
from run_geometry_support import ADAPTIVE, BASELINE, FILTERED, classification
from run_pause_regrasp import ACTUATORS


ESTIMATORS = ("tactile", "geometry", "tactile_and_geometry")
ESTIMATOR_LABELS = {"tactile": "Tacto", "geometry": "Geometría", "tactile_and_geometry": "Tacto y geometría"}
METHODS = (BASELINE, ADAPTIVE, FILTERED)
LABELS = {BASELINE: "Meñique fijo", ADAPTIVE: "Selector táctil", FILTERED: "Selector con geometría"}
COLORS = dict(zip(METHODS, ("#59636d", "#aa5c11", "#127963")))
ESTIMATOR_COLORS = ("#aa5c11", "#425a83", "#127963")


def plot_summary(output, summary):
    fig = Figure(figsize=(10.8, 4.3), layout="constrained")
    detection, control = fig.subplots(1, 2)
    positions = np.arange(2)
    offline = summary["offline"]["ring_after_ramp_with_excess"]
    for index, name in enumerate(ESTIMATORS):
        row = offline[name]
        bars = detection.bar(positions + (index - 1) * .24, [row["precision"], row["recall"]],
                             width=.23, color=ESTIMATOR_COLORS[index], label=ESTIMATOR_LABELS[name])
        detection.bar_label(bars, labels=[f"{row[key]:.1%}".replace(".", ",") for key in ("precision", "recall")], padding=3)
    detection.set_xticks(positions, ["Precisión", "Cobertura"])
    detection.yaxis.set_major_formatter(PercentFormatter(1))
    detection.set_ylim(0, 1.15)
    detection.set_title("Apoyo del anular tras la rampa")
    detection.legend(loc="upper left", frameon=False)
    outcomes = summary["control"]["outcomes"]
    for index, name in enumerate(METHODS):
        row = outcomes[name]["by_case"]["outward"]
        bars = control.bar(positions + (index - 1) * .24, [row["joint"], row["drops"]], width=.23,
                           color=COLORS[name], label=LABELS[name])
        control.bar_label(bars, padding=3)
    control.set_xticks(positions, ["Recuperación y giro", "Caídas"])
    control.set_ylabel("Ensayos")
    control.yaxis.set_major_locator(MaxNLocator(integer=True))
    control.set_title("Pulso hacia fuera")
    control.set_ylim(0, control.get_ylim()[1] * 1.22)
    control.legend(frameon=False, loc="upper left")
    for axis in (detection, control):
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("La proximidad al cubo como filtro del apoyo táctil")
    fig.savefig(output / "geometry-support-results.png", dpi=160)


def choose_example(output, summary):
    candidates = []
    for coefficient in summary["by_coefficient"]:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["method"]): row for row in csv.DictReader(file) if row["condition"] == "outward"}
        for seed, method in table:
            if method != ADAPTIVE:
                continue
            rows = {name: table[seed, name] for name in METHODS}
            tactile, geometry = rows[ADAPTIVE], rows[FILTERED]
            suppressed = int(tactile["finger_assist_frames"]) - int(geometry["finger_assist_frames"])
            if tactile["ramp_completion_frame"] and suppressed > 0 and tactile["dropped"] == "False":
                rank = (tactile["selected_real_support_frames"] == "0", coefficient == "1.00", suppressed)
                candidates.append((rank, (coefficient, folder, rows)))
    return max(candidates, key=lambda value: value[0])[1] if candidates else None


def support_by_finger(output, summary):
    model = summary["filter"]["approximation"]
    margin = summary["filter"]["margin_mm"] / 1000
    held_out = []
    for coefficient in summary["by_coefficient"]:
        path = output / f"mu-{coefficient}" / "matched-support-measurements.npz"
        with np.load(path) as data:
            scope = data["post_ramp_excess"] & (data["case"] == "outward")
            held_out.append((data["truth"][scope], data["tactile"][scope], data[model][scope, 1, :] <= margin))
    truth, tactile, filtered = (np.concatenate(arrays) for arrays in zip(*held_out))
    return {digit: {"tactile": classification(truth[:, idx], tactile[:, idx]),
                    "tactile_and_geometry": classification(truth[:, idx], filtered[:, idx])}
            for idx, digit in enumerate(ACTUATORS)}


def plot_example(output, example, margin):
    coefficient, folder, group = example
    selected = group[ADAPTIVE]
    start, duration = int(selected["pulse_start_action"]), int(selected["pulse_duration_steps"])
    ramp = int(selected["ramp_completion_frame"])
    fig = Figure(figsize=(10.5, 9.0), layout="constrained")
    yaw, load, distance, command = axes = fig.subplots(4, 1, sharex=True)
    for name, row in group.items():
        color, label = COLORS[name], LABELS[name]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            yaw.plot(frame, data["yaw_deg"], color=color, label=label, lw=1.6)
            if name != BASELINE:
                load.plot(frame, data["rf_tactile_peak_n"], color=color, linestyle="--", lw=1.4,
                          label="Sensor táctil" if name == FILTERED else None)
                load.plot(frame, data["contact_force_n"][:, tuple(CONTACT_GROUPS).index("rf")],
                          color=color, lw=1.6, label="Anular contra el cubo" if name == FILTERED else None)
                measured = data["rf_nearest_loaded_site_m"] * 1000
                distance.plot(frame, np.where(np.isfinite(measured), measured, np.nan), color=color, lw=1.6)
                command.step(frame, data["auxiliary_finger_command"], where="post", color=color, lw=1.6)
    yaw.axhspan(TARGET_DEG - TARGET_TOLERANCE_DEG, TARGET_DEG + TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    yaw.set_ylabel("Giro relativo (°)")
    yaw.legend(frameon=False, loc="best", ncols=3)
    load.axhline(SUPPORT_THRESHOLD_N, color=".45", linestyle=":", linewidth=1)
    load.set_ylabel("Fuerza del anular (N)")
    load.legend(frameon=False, loc="best")
    distance.axhline(margin, color=".45", linestyle=":", linewidth=1)
    distance.set_ylabel("Sitio cargado más\ncercano al cubo (mm)")
    command.set_ylabel("Refuerzo\nnormalizado")
    command.set_xlabel("Fotograma  ·  40 ms por paso")
    for axis in axes:
        axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.4)
        axis.axvline(ramp, linestyle="--", color=".45", linewidth=1)
        axis.set_xlim(max(13, start - 8), frame[-1])
        axis.grid(axis="y", alpha=.2)
    mu = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {selected['seed']} · pulso hacia fuera · fricción {mu}\n"
                 f"Pulso sombreado en beige · Rampa completa en el cuadro {ramp}")
    fig.savefig(output / "geometry-support-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    plot_summary(args.run, summary)
    by_finger = support_by_finger(args.run, summary)
    (args.run / "outward-support-by-finger.json").write_text(json.dumps(by_finger, indent=2) + "\n", encoding="utf-8")
    example = choose_example(args.run, summary)
    if example is not None:
        plot_example(args.run, example, summary["filter"]["margin_mm"])
        coefficient, _, rows = example
        (args.run / "example.json").write_text(json.dumps({"coefficient": coefficient, "rows": rows}, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
