"""Plot the three grip strategies and representative paired trajectories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from run_closed_loop import DROP_DEPTH_M, RECOVERY_STEPS, TARGET_TOLERANCE_DEG
from run_grip_comparison import METHODS
from run_pause_regrasp import CASES


LABELS = {"nominal": "Giro nominal", "continuous": "Refuerzo continuo", "brief": "Corrección breve"}
COLORS = dict(zip(METHODS, ("#59636d", "#aa5c11", "#127963")))
CASE_LABELS = dict(zip(CASES, ("Sin pulso", "Lateral", "Ascendente", "Hacia fuera")))


def plot_results(output, report):
    metrics = report["outcomes"]
    fig = Figure(figsize=(10.7, 4.3), layout="constrained")
    drops, joint = fig.subplots(1, 2)
    positions = np.arange(len(CASES))
    for index, variant in enumerate(METHODS):
        values = [metrics[variant]["by_case"][case] for case in CASES]
        offset = (index - 1) * .24
        for axis, key in ((drops, "drops"), (joint, "joint")):
            scores = [row[key] / row["episodes"] for row in values]
            axis.bar(positions + offset, scores, width=.23, color=COLORS[variant], label=LABELS[variant])
    drops.set_ylabel("Ensayos con caída")
    joint.set_ylabel("Ensayos con recuperación y giro")
    for axis in (drops, joint):
        axis.set_xticks(positions, [CASE_LABELS[case] for case in CASES])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_ylim(0, min(1., axis.get_ylim()[1] * 1.18))
        axis.grid(axis="y", alpha=.2)
    drops.legend(frameon=False, loc="best")
    fig.suptitle("Comparación emparejada de tres estrategias de agarre")
    fig.savefig(output / "grip-comparison-results.png", dpi=160)


def choose_examples(output, coefficients):
    folders = ["1.00", *[name for name in coefficients if name != "1.00"]]
    candidates = {variant: [] for variant in METHODS[1:]}
    for coefficient in folders:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["condition"], row["method"]): row for row in csv.DictReader(file)}
        for seed, case, variant in table:
            if variant not in ("continuous", "brief") or case == "control":
                continue
            rows = {method: table[seed, case, method] for method in METHODS}
            rescued = rows["nominal"]["dropped"] == "True" and rows[variant]["dropped"] == "False"
            if rescued:
                other = "continuous" if variant == "brief" else "brief"
                rank = (rows[other]["dropped"] == "True", rows[variant]["recovery_and_goal"] == "True",
                        coefficient == "1.00")
                candidates[variant].append((rank, (coefficient, folder, rows)))
    return {variant: max(options, key=lambda option: option[0])[1] for variant, options in candidates.items() if options}


def record_alarm_timing(output, coefficients):
    comparisons = []
    for coefficient in coefficients:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            rows = {(row["seed"], row["condition"], row["method"]): row for row in csv.DictReader(file)}
        for (seed, case, variant), row in rows.items():
            if variant != "brief" or case == "control":
                continue
            nominal = rows[seed, case, "nominal"]
            start = int(row["pulse_start_action"])
            with np.load(folder / nominal["trace"]) as data:
                onsets = np.flatnonzero(data["support_loss_onset"][start + 1:start + RECOVERY_STEPS + 1])
            target = int(onsets[0]) + start + 1 if onsets.size else None
            alarm = int(row["first_alarm_frame"]) if row["first_alarm_frame"] else None
            comparisons.append({
                "friction": coefficient, "seed": seed, "case": case, "pulse_start_action": start,
                "brief_alarm_frame": alarm, "nominal_loss_frame": target,
                "lead_frames": target - alarm if target is not None and alarm is not None else None,
                "nominal_dropped": nominal["dropped"], "brief_dropped": row["dropped"],
            })
    with (output / "alarm-timing.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=comparisons[0].keys())
        writer.writeheader()
        writer.writerows(comparisons)


def plot_example(output, coefficient, folder, rows, selected, detector):
    reference = rows["nominal"]
    start, duration = int(reference["pulse_start_action"]), int(reference["pulse_duration_steps"])
    fig = Figure(figsize=(10.1, 9.2), layout="constrained")
    score, support, height, command, yaw = axes = fig.subplots(5, 1, sharex=True)
    for variant, row in rows.items():
        color, label = COLORS[variant], LABELS[variant]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            score.plot(frame[:-1], data["trigger_score"], linewidth=1.5, color=color)
            support.step(frame, data["supporting_fingers"], where="post", label=label, linewidth=1.6, color=color)
            height.plot(frame, 100 * data["height_above_palm_m"], linewidth=1.6, color=color)
            yaw.plot(frame, data["yaw_error_deg"], linewidth=1.6, color=color)
            command.step(frame, data["light_grip_command"] + data["regrasp_command"], where="post",
                         linewidth=1.6, color=color)
            confirmed = np.flatnonzero(data["drop_confirmed_at_frame"])
            if confirmed.size:
                at = confirmed[0]
                height.scatter(at, 100 * data["height_above_palm_m"][at], marker="x", s=32, color=color, zorder=5)
            if variant == "brief" and row["first_alarm_frame"]:
                alarm = int(row["first_alarm_frame"])
                score.axvline(alarm, linestyle="--", color=color, linewidth=1.2, label="Detección y corrección")
            if row["resume_frame"]:
                command.axvline(int(row["resume_frame"]), linestyle=":", color=color, linewidth=1.2, label="Reanudación")
    score.axhline(detector["threshold"], linestyle=":", color=".45", linewidth=1.2, label="Umbral fijo")
    score.set_yscale("symlog", linthresh=.02)
    score.set_ylim(bottom=0)
    score.legend(frameon=False, loc="upper right", ncols=2)
    score.set_ylabel("Cambio de\nvelocidad (m/s)" if detector["scorer"] == "velocity_change" else "Velocidad (m/s)")
    support.set_ylabel("Dedos en apoyo")
    support.yaxis.set_major_locator(MaxNLocator(integer=True))
    support.legend(frameon=False, loc="upper right", ncols=3)
    height.axhline(-100 * DROP_DEPTH_M, linestyle=":", color=".45", linewidth=1.2)
    height.set_ylabel("Altura relativa\na la palma (cm)")
    command.set_ylabel("Refuerzo\nnormalizado")
    if command.get_legend_handles_labels()[0]:
        command.legend(frameon=False, loc="upper right")
    yaw.axhspan(0, TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    yaw.set_ylabel("Error angular (°)")
    yaw.set_xlabel("Fotograma  ·  40 ms por paso")
    for axis in axes:
        axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.35)
        axis.set_xlim(max(13, start - 9), frame[-1])
        axis.grid(axis="y", alpha=.18)
    coeff = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {reference['seed']} · pulso {CASE_LABELS[reference['condition']].lower()} · fricción {coeff}\n"
                 "Pulso sombreado en beige · Caídas confirmadas marcadas con ×")
    fig.savefig(output / f"{selected}-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    plot_results(args.run, report["overall"])
    record_alarm_timing(args.run, report["by_coefficient"])
    examples = choose_examples(args.run, report["by_coefficient"])
    report = {}
    for selected, (coefficient, folder, rows) in examples.items():
        plot_example(args.run, coefficient, folder, rows, selected, protocol["detector"])
        report[selected] = {"coefficient": coefficient, "rows": rows}
    (args.run / "examples.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
