"""Plot the measured pulse response and the matched closed-loop comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from record_rollout import SUPPORT_THRESHOLD_N
from run_closed_loop import TARGET_DEG, TARGET_TOLERANCE_DEG
from run_loaded_finger_yaw import BASELINE, CALIBRATED, DIGITS
from run_recovery_lead import bootstrap_effect


LABELS = {"ff": "Índice", "mf": "Medio", "th": "Pulgar",
          BASELINE: "Meñique fijo", CALIBRATED: "Corrección calibrada"}
COLORS = {BASELINE: "#59636d", CALIBRATED: "#127963"}


def plot_results(output, calibration, summary):
    fig = Figure(figsize=(10.9, 4.3), layout="constrained")
    response, control = fig.subplots(1, 2)
    positions = np.arange(len(DIGITS))
    for index, direction in enumerate((-1, 1)):
        observations = [calibration["candidates"][digit][str(direction)] for digit in DIGITS]
        gains = [row["gain_deg"] if row["gain_deg"] is not None else 0 for row in observations]
        labels = [str(row["true_support_at_start"]) if row["true_support_at_start"] else "0" for row in observations]
        bars = response.bar(positions + (index - .5) * .30, gains, width=.27,
                            color=("#425a83", "#aa5c11")[index], label=("Pulso −0,12", "Pulso +0,12")[index])
        response.bar_label(bars, labels=labels, padding=4)
    response.set_xticks(positions, [LABELS[digit] for digit in DIGITS])
    response.set_ylabel("Reducción media del error a 240 ms (°)")
    response.axhline(0, color=".45", linestyle="--", linewidth=1)
    response.set_title("Calibración en apoyo real · número de pruebas por barra", fontsize=10)
    response.legend(frameon=False, loc="best")
    lo, hi = response.get_ylim()
    response.set_ylim(lo - (hi - lo) * .10, hi + (hi - lo) * .13)
    for index, name in enumerate((BASELINE, CALIBRATED)):
        row = summary["overall"]["outcomes"][name]["by_case"]["outward"]
        bars = control.bar(np.arange(2) + (index - .5) * .30, [row["joint"], row["drops"]], width=.27,
                           color=COLORS[name], label=LABELS[name])
        control.bar_label(bars, padding=4)
    control.set_xticks(np.arange(2), ["Recuperación y giro", "Caídas"])
    control.set_title("Pulso hacia fuera en semillas nuevas")
    control.yaxis.set_major_locator(MaxNLocator(integer=True))
    control.set_ylabel("Ensayos")
    control.set_ylim(0, control.get_ylim()[1] * 1.22)
    control.legend(frameon=False, loc="upper left")
    for axis in (response, control):
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Ajustes breves de los dedos en contacto con el cubo")
    fig.savefig(output / "loaded-finger-yaw-results.png", dpi=160)


def choose_trial(output, coefficients):
    ranked = []
    for coefficient in coefficients:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["method"]): row for row in csv.DictReader(file) if row["condition"] == "outward"}
        for seed, method in table:
            if method != CALIBRATED:
                continue
            group = {name: table[seed, name] for name in (BASELINE, CALIBRATED)}
            fixed, selected = group[BASELINE], group[CALIBRATED]
            if not fixed["ramp_completion_frame"] or fixed["dropped"] == "True" or selected["dropped"] == "True":
                continue
            gain = float(fixed["final_yaw_error_deg"]) - float(selected["final_yaw_error_deg"])
            rank = (selected["recovery_and_goal"] == "True" and fixed["recovery_and_goal"] == "False",
                    int(selected["finger_assist_frames"]) > 0, float(fixed["final_yaw_error_deg"]) < 48., gain)
            ranked.append((rank, (coefficient, folder, group)))
    return max(ranked, key=lambda value: value[0])[1] if ranked else None


def support_tradeoff(output, coefficients):
    keys = ("losses_after_pulse", "low_support_frames")
    pairs = {"disturbed": [], "outward": []}
    for coefficient in coefficients:
        path = output / f"mu-{coefficient}" / "episodes.csv"
        with path.open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["condition"], row["method"]):
                     {"seed": int(row["seed"]), **{name: int(row[name]) for name in keys}}
                     for row in csv.DictReader(file) if row["condition"] != "control"}
        for seed, case, method in table:
            if method == CALIBRATED:
                pair = table[seed, case, CALIBRATED], table[seed, case, BASELINE]
                pairs["disturbed"].append(pair)
                if case == "outward":
                    pairs["outward"].append(pair)
    return {case: {name: bootstrap_effect(group, name) for name in keys} for case, group in pairs.items()}


def plot_trial(output, example):
    coefficient, folder, group = example
    baseline = group[BASELINE]
    start, duration = int(baseline["pulse_start_action"]), int(baseline["pulse_duration_steps"])
    ramp = int(baseline["ramp_completion_frame"])
    fig = Figure(figsize=(10.5, 8.5), layout="constrained")
    yaw, finger, pressure, contact = axes = fig.subplots(4, 1, sharex=True)
    for name, row in group.items():
        color = COLORS[name]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            yaw.plot(frame, data["yaw_deg"], label=LABELS[name], color=color, lw=1.6)
            contact.step(frame, data["supporting_fingers"], where="post", color=color, lw=1.6)
            if name == CALIBRATED:
                code = [DIGITS.index(digit) + 1 if digit else 0 for digit in data["selected_finger"]]
                finger.step(frame, code, where="post", color=color, lw=1.6)
                pressure.plot(frame, data["selected_finger_contact_n"], color=color, lw=1.6)
                for pulse in np.flatnonzero(data["angular_pulse_started"]):
                    finger.axvline(pulse, color=color, linestyle=":", linewidth=1)
    yaw.axhspan(TARGET_DEG - TARGET_TOLERANCE_DEG, TARGET_DEG + TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    yaw.set_ylabel("Giro relativo (°)")
    yaw.legend(frameon=False, loc="best")
    finger.set_yticks(range(4), ["Sin ajuste", *(LABELS[digit] for digit in DIGITS)])
    finger.set_ylabel("Dedo elegido")
    pressure.set_ylabel("Apoyo real del\ndedo elegido (N)")
    pressure.axhline(SUPPORT_THRESHOLD_N, color=".45", linestyle=":", linewidth=1)
    pressure.set_ylim(bottom=0)
    contact.set_ylabel("Dedos en apoyo")
    contact.set_xlabel("Fotograma  ·  40 ms por paso")
    contact.yaxis.set_major_locator(MaxNLocator(integer=True))
    for axis in axes:
        axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.4)
        axis.axvline(ramp, color=".45", linestyle="--", linewidth=1)
        axis.set_xlim(max(13, start - 8), frame[-1])
        axis.grid(axis="y", alpha=.18)
    mu = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {baseline['seed']} · pulso hacia fuera · fricción {mu}\n"
                 f"Pulso sombreado en beige · Rampa completa en el cuadro {ramp}")
    fig.savefig(output / "loaded-finger-yaw-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    calibration = json.loads((args.run / "calibration-before-test.json").read_text(encoding="utf-8"))
    plot_results(args.run, calibration, summary)
    tradeoff = support_tradeoff(args.run, summary["by_coefficient"])
    (args.run / "support-tradeoff.json").write_text(json.dumps(tradeoff, indent=2) + "\n", encoding="utf-8")
    example = choose_trial(args.run, summary["by_coefficient"])
    if example is not None:
        plot_trial(args.run, example)
        coefficient, _, rows = example
        (args.run / "example.json").write_text(json.dumps({"coefficient": coefficient, "rows": rows}, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
