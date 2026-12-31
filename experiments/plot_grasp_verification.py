"""Plot the paired ramp comparison and an example from the saved frames."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, PercentFormatter

from run_closed_loop import TARGET_TOLERANCE_DEG
from run_grasp_verification import RAMPS, TRIGGERS


TRIGGER_LABELS = {"reactive": "Reactivo", "persistence": "Persistencia", "forecast": "Pronóstico C"}
TRIGGER_COLORS = dict(zip(TRIGGERS, ("#425a83", "#aa5c11", "#127963")))
RAMP_LABELS = {"current": "Rampa actual", "geometry": "Con comprobación de pose"}
RAMP_COLORS = {"current": "#86614c", "geometry": "#127963"}
CASE_LABELS = {"control": "sin pulso", "lateral": "pulso lateral", "upward": "pulso ascendente", "outward": "pulso hacia fuera"}


def plot_summary(output, report):
    coefficients = report["coefficients"]
    fig = Figure(figsize=(10.8, 4.5), layout="constrained")
    counts, paired = fig.subplots(1, 2)
    positions = np.arange(len(coefficients))
    for index, variant in enumerate(RAMPS):
        values = [sum(result["triggers"][trigger]["resume_all"][variant]["after_confirmed_drop"] for trigger in TRIGGERS)
                  for result in coefficients.values()]
        bars = counts.bar(positions + (index - .5) * .32, values, width=.29,
                          color=RAMP_COLORS[variant], label=RAMP_LABELS[variant])
        counts.bar_label(bars, padding=3)
    counts.set_ylabel("Reanudaciones tras confirmar caída")
    counts.yaxis.set_major_locator(MaxNLocator(integer=True))
    counts.set_ylim(0, counts.get_ylim()[1] * 1.28)
    counts.legend(frameon=False, loc="upper right")
    for index, trigger in enumerate(TRIGGERS):
        diffs = [result["triggers"][trigger]["geometry_minus_current"]["disturbed"]["joint_success"]
                 for result in coefficients.values()]
        means = [value["mean_delta"] for value in diffs]
        low, high = np.array([value["paired_seed_ci_95"] for value in diffs]).T
        x = positions + (index - 1) * .13
        color = TRIGGER_COLORS[trigger]
        paired.vlines(x, low, high, color=color, lw=1.6)
        paired.scatter(x, means, color=color, label=TRIGGER_LABELS[trigger], s=27)
    paired.axhline(0, color=".45", linestyle="--", linewidth=1)
    paired.set_ylabel("Cambio en recuperación y giro (puntos porcentuales)")
    paired.yaxis.set_major_formatter(PercentFormatter(1, symbol=""))
    paired.legend(frameon=False, loc="best")
    for axis in (counts, paired):
        axis.set_xticks(positions, [label.replace(".", ",") for label in coefficients])
        axis.set_xlabel("Fricción deslizante del cubo")
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("La comprobación geométrica antes de reanudar el giro")
    fig.savefig(output / "grasp-verification-results.png", dpi=160)


def choose_example(output, coefficients):
    for coefficient in ("1.00", *[value for value in coefficients if value != "1.00"]):
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["condition"], row["trigger"], row["ramp"]): row for row in csv.DictReader(file)}
        for trigger in ("forecast", "reactive", "persistence"):
            for (seed, case, arm, variant), row in table.items():
                if arm != trigger or variant != "current" or row["resume_after_confirmed_drop"] != "True":
                    continue
                other = table[seed, case, trigger, "geometry"]
                if not other["resume_frame"]:
                    return coefficient, folder, {"current": row, "geometry": other}
    return None


def plot_example(output, coefficient, folder, rows, radius):
    selected = rows["current"]
    start = int(selected["pulse_start_action"])
    duration = int(selected["pulse_duration_steps"])
    resume = int(selected["resume_frame"])
    alarm = int(selected["first_alarm_frame"])
    fig = Figure(figsize=(9.9, 8.6), layout="constrained")
    distance, supporting, angle, scale = axes = fig.subplots(4, 1, sharex=True)
    for variant, row in rows.items():
        color, label = RAMP_COLORS[variant], RAMP_LABELS[variant]
        with np.load(folder / row["trace"]) as data:
            frames = np.arange(len(data["time_s"]))
            distance.plot(frames, data["grasp_anchor_distance_m"] * 100, color=color, lw=1.8, label=label)
            supporting.step(frames, data["supporting_fingers"], where="post", color=color, lw=1.6)
            supporting.step(frames, data["tactile_supporting_fingers"], where="post", color=color,
                            linestyle=":", lw=1.6, alpha=.9)
            if variant == "current":
                first_confirmed = int(np.flatnonzero(data["drop_confirmed_at_frame"])[0])
            angle.plot(frames, data["yaw_error_deg"], color=color, lw=1.6)
            scale.step(frames, data["turn_scale"], where="post", color=color, lw=1.7)
            blocked = np.flatnonzero(data["resume_blocked_by_pose"])
            if blocked.size:
                scale.scatter(blocked, np.zeros(len(blocked)), marker="x", s=25, color=color,
                              label="Cuadros en que la pose impide reanudar", zorder=5)
    distance.axhline(radius * 100, linestyle="--", color=".4", linewidth=1.2, label="Radio de la zona")
    distance.set_yscale("symlog", linthresh=6.)
    upper = distance.get_ylim()[1]
    distance.yaxis.set_major_locator(FixedLocator([tick for tick in (0, 5, 10, 20, 50, 100, 200, 500) if tick <= upper]))
    distance.yaxis.set_major_formatter(FuncFormatter(lambda tick, _: f"{tick:g}"))
    distance.set_ylabel("Distancia al centro\nde la zona (cm)")
    distance.legend(frameon=False, loc="best", ncols=2)
    supporting.set_ylabel("Dedos en apoyo")
    supporting.yaxis.set_major_locator(MaxNLocator(integer=True))
    supporting.plot([], [], color=".4", label="Contacto dedo–cubo", lw=1.6)
    supporting.plot([], [], color=".4", label="Estimación táctil", lw=1.6, ls=":")
    supporting.legend(frameon=False, loc="best", ncols=2)
    angle.axhspan(0, TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    angle.set_ylabel("Error angular (°)")
    scale.axvline(resume, color=RAMP_COLORS["current"], linewidth=1.2, linestyle="--", label="Reanudación de la rampa actual")
    scale.set_ylabel("Escala de giro")
    scale.legend(frameon=False, loc="best")
    for axis in axes:
        axis.axvspan(start, start + duration, color="#dfc5ae", alpha=.4)
        axis.axvline(alarm, color=".6", linewidth=1.1, linestyle=":")
        axis.axvline(first_confirmed, color=".35", linewidth=1.1, linestyle=":")
        axis.grid(axis="y", alpha=.18)
        axis.set_xlim(max(0, min(alarm, start) - 6), min(frames[-1], resume + 20))
    scale.set_xlabel("Fotograma  ·  40 ms por paso")
    case, trigger = CASE_LABELS[selected["condition"]], TRIGGER_LABELS[selected["trigger"]]
    coeff = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {selected['seed']} · {case} · fricción {coeff} · {trigger}\n"
                 f"Alarma en el cuadro {alarm} y caída confirmada en {first_confirmed}")
    fig.savefig(output / "paired-resume-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    plot_summary(args.run, report)
    example = choose_example(args.run, report["coefficients"])
    if example is not None:
        coefficient, folder, rows = example
        plot_example(args.run, coefficient, folder, rows, protocol["zone"]["radius_m"])
        (args.run / "example.json").write_text(json.dumps({"coefficient": coefficient, "rows": rows}, indent=2) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
