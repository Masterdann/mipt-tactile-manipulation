"""Plot detector errors, latency and matched frame-level examples."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from run_detector_fusion import METHODS


LABELS = {"current": "Detector actual", "retuned_speed": "Velocidad recalibrada", "fusion": "Velocidad y tacto"}
COLORS = dict(zip(METHODS, ("#59636d", "#aa5c11", "#127963")))
CASES = {"control": "sin pulso", "lateral": "pulso lateral", "upward": "pulso ascendente", "outward": "pulso hacia fuera"}


def plot_performance(output, metrics):
    fig = Figure(figsize=(10.5, 4.3), layout="constrained")
    false_alarms, latency = fig.subplots(1, 2)
    positions = np.arange(len(METHODS))
    rates = [metrics[name]["false_alarms"] / metrics[name]["controls"] for name in METHODS]
    bars = false_alarms.bar(positions, rates, width=.63, color=[COLORS[name] for name in METHODS])
    false_alarms.bar_label(bars, labels=[f"{100 * value:.1f} %".replace(".", ",") for value in rates], padding=7)
    false_alarms.axhline(.05, color=".45", linestyle="--", linewidth=1, label="Meta del 5 %")
    false_alarms.set_xticks(positions, [LABELS[name] for name in METHODS], rotation=12, ha="right")
    false_alarms.set_ylabel("Controles sin pulso con alarma")
    false_alarms.set_ylim(0, max(.05, *rates) * 1.28)
    false_alarms.yaxis.set_major_formatter(PercentFormatter(1))
    false_alarms.legend(frameon=False, loc="upper right")
    time = np.arange(1, 7)
    for name in METHODS:
        data = metrics[name]
        histogram = data["late_frame_histogram"]
        detection = np.cumsum([histogram.get(str(step), 0) for step in time]) / data["disturbed"]
        latency.step(np.r_[0, time] * 40, np.r_[0., detection], where="post", label=LABELS[name],
                     linewidth=1.6, color=COLORS[name])
        latency.scatter(time[:3] * 40, detection[:3], s=25, color=COLORS[name])
    latency.axvline(40, color=".55", linestyle=":", linewidth=1)
    latency.set_xticks(np.arange(7) * 40)
    latency.set_xlabel("Tiempo desde el inicio del pulso (ms)")
    latency.set_ylabel("Ensayos con detección tras el pulso")
    latency.yaxis.set_major_formatter(PercentFormatter(1))
    latency.set_ylim(0, 1)
    latency.legend(frameon=False, loc="lower right")
    for axis in (false_alarms, latency):
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Falsas alarmas y rapidez de los detectores")
    fig.savefig(output / "alarm-and-latency.png", dpi=160)


def choose_examples(output, coefficients):
    selected = {}
    folder_order = ["1.00", *[name for name in coefficients if name != "1.00"]]
    for coefficient in folder_order:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["condition"], row["method"]): row for row in csv.DictReader(file)}
        pairs = ((seed, case) for seed, case, method in table if method == "current")
        for seed, case in pairs:
            group = {name: table[seed, case, name] for name in METHODS}
            current, tuned, fusion = (group[name] for name in METHODS)
            example = coefficient, folder, group
            if case == "control" and current["alarmed"] == "True" and fusion["alarmed"] == "False":
                selected.setdefault("false-alarm", example)
            if case != "control" and fusion["first_frame"] == "True" and tuned["first_frame"] == "False":
                if fusion["tactile_route_required"] == "True":
                    selected.setdefault("tactile-detection", example)
    return selected


def plot_example(output, example, detector_settings, filename):
    coefficient, folder, group = example
    reference = group["current"]
    start, duration = int(reference["pulse_start_action"]), int(reference["pulse_duration_steps"])
    fusion = detector_settings["fusion"]
    fig = Figure(figsize=(10.3, 8.5), layout="constrained")
    speed, tactile, support, closure = axes = fig.subplots(4, 1, sharex=True)
    if reference["condition"] == "control":
        focus = int(reference["first_alarm_frame"])
    else:
        focus = start
    for name, row in group.items():
        color, label = COLORS[name], LABELS[name]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            speed.plot(frame, data["velocity_change_m_s"], color=color, lw=1.6)
            tactile.plot(frame, data["tactile_unloading_ratio"], color=color, lw=1.6)
            support.step(frame, data["supporting_fingers"], where="post", color=color, lw=1.6, label=label)
            closure.step(frame, data["regrasp_command"], where="post", color=color, lw=1.7)
            if row["first_alarm_frame"]:
                alarm = int(row["first_alarm_frame"])
                closure.axvline(alarm, color=color, linestyle="--", lw=1.1)
    speed.axhline(fusion["velocity_high"], linestyle="--", color=".45", linewidth=1, label="Umbral alto")
    speed.axhline(detector_settings["current"]["threshold"], linestyle=":", color=".45", linewidth=1,
                  label="Umbral actual")
    if fusion["velocity_low"] != detector_settings["current"]["threshold"]:
        speed.axhline(fusion["velocity_low"], linestyle="-.", color=".55", linewidth=1, label="Umbral moderado")
    speed.legend(frameon=False, loc="upper right")
    if speed.get_ylim()[1] > .1:
        speed.set_yscale("symlog", linthresh=.02)
    else:
        speed.yaxis.set_major_locator(MaxNLocator(nbins=5))
    speed.set_ylim(bottom=0)
    speed.set_ylabel("Cambio de\nvelocidad (m/s)")
    tactile.axhline(fusion["unloading"], linestyle=":", color=".45", linewidth=1, label="Umbral táctil")
    tactile.set_ylabel("Descarga táctil")
    tactile.yaxis.set_major_formatter(PercentFormatter(1))
    tactile.legend(frameon=False, loc="upper right")
    support.yaxis.set_major_locator(MaxNLocator(integer=True))
    support.set_ylabel("Dedos en apoyo")
    support.legend(frameon=False, loc="upper right", ncols=3)
    closure.set_ylabel("Refuerzo\nnormalizado")
    closure.set_xlabel("Fotograma  ·  40 ms por paso")
    for axis in axes:
        if reference["condition"] != "control":
            axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.4)
        axis.set_xlim(max(14, focus - 7), min(frame[-1], focus + 27))
        axis.grid(axis="y", alpha=.19)
    fig.suptitle(f"Semilla {reference['seed']} · {CASES[reference['condition']]} · fricción {coefficient.replace('.', ',')}")
    fig.savefig(output / filename, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    plot_performance(args.run, summary["overall"]["detection"])
    examples = choose_examples(args.run, summary["by_coefficient"])
    report = {}
    for kind, item in examples.items():
        plot_example(args.run, item, protocol["detectors"], f"{kind}-by-frame.png")
        coefficient, _, rows = item
        report[kind] = {"coefficient": coefficient, "rows": rows}
    (args.run / "examples.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
