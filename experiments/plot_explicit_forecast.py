"""Plot the frozen-alarm results and paired examples from the saved rollouts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from run_closed_loop import RECOVERY_STEPS, TARGET_DEG, TARGET_TOLERANCE_DEG
from run_explicit_forecast import ARMS, SCORED
from run_pause_regrasp import CASES


LABELS = {"nominal": "Nominal", "reactive": "Reactivo", "persistence": "Persistencia", "forecast": "Pronóstico C"}
COLORS = dict(zip(ARMS, ("#82929a", "#425a83", "#aa5c11", "#127963")))
CASE_LABELS = dict(zip(CASES, ("sin pulso", "lateral", "ascendente", "hacia fuera")))


def plot_summary(output, report):
    coefficients = report["coefficients"]
    fig = Figure(figsize=(10.8, 4.2), layout="constrained")
    joint, paired = fig.subplots(1, 2)
    positions = np.arange(len(coefficients))
    for index, arm in enumerate(ARMS):
        stats = [entry["metrics"][arm]["disturbed"] for entry in coefficients.values()]
        rates = [row["joint"] / row["episodes"] for row in stats]
        label = "Persistencia sin disparo" if arm == "persistence" and report["thresholds"][arm] is None else LABELS[arm]
        joint.bar(positions + (index - 1.5) * .19, rates, width=.18, label=label, color=COLORS[arm])
    joint.set_xticks(positions, [label.replace(".", ",") for label in coefficients])
    joint.set_xlabel("Fricción deslizante del cubo")
    joint.set_ylabel("Recuperación y giro en el mismo ensayo")
    joint.yaxis.set_major_formatter(PercentFormatter(1))
    joint.legend(frameon=False, loc="upper left", ncols=2)
    joint.set_ylim(0, max(joint.get_ylim()[1] * 1.25, .35))
    for index, reference in enumerate(("persistence", "reactive")):
        values = [entry["paired"][f"forecast_minus_{reference}"]["disturbed"]["joint_success"]
                  for entry in coefficients.values()]
        means = np.array([value["mean_delta"] for value in values])
        low, high = np.array([value["paired_seed_ci_95"] for value in values]).T
        x = positions + (-.11 if index == 0 else .11)
        paired.vlines(x, low, high, color=COLORS[reference], lw=1.6)
        paired.scatter(x, means, color=COLORS[reference], label=f"Frente a {LABELS[reference].lower()}", s=26)
    paired.axhline(0, color=".45", linestyle="--", linewidth=1)
    paired.set_xticks(positions, [label.replace(".", ",") for label in coefficients])
    paired.set_xlabel("Fricción deslizante del cubo")
    paired.set_ylabel("Cambio con pronóstico (puntos porcentuales)")
    paired.yaxis.set_major_formatter(PercentFormatter(1, symbol=""))
    handles, labels = paired.get_legend_handles_labels()
    paired.legend(handles, labels, frameon=False, loc="best")
    for ax in (joint, paired):
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("La misma maniobra activada por tres disparadores")
    fig.savefig(output / "joint-success-and-effects.png", dpi=160)


def choose_examples(rows):
    forecast, persistence = ({(row["seed"], row["condition"]): row for row in rows if row["method"] == arm}
                             for arm in ("forecast", "persistence"))
    disturbed = sorted(key for key in forecast if key[1] != "control")
    failure = next((key for key in disturbed if forecast[key]["nominal_loss_in_next_horizon"] == "True"
                    and forecast[key]["dropped"] == "True"), None)
    if failure is None:
        failure = next((key for key in disturbed if forecast[key]["first_alarm_frame"]
                        and forecast[key]["recovery_and_goal"] == "False"), disturbed[0])
    benefit = next((key for key in disturbed if forecast[key]["recovery_and_goal"] == "True"
                    and persistence[key]["recovery_and_goal"] == "False"), None)
    return {"failure": failure, **({"benefit": benefit} if benefit is not None else {})}


def plot_example(output, folder, key, rows, thresholds, name):
    seed, case = key
    selected = {row["method"]: row for row in rows if (row["seed"], row["condition"]) == key}
    onset = int(selected["nominal"]["pulse_start_action"])
    pulse_steps = int(selected["nominal"]["pulse_duration_steps"])
    traces = {}
    for arm, row in selected.items():
        with np.load(folder / row["trace"]) as data:
            traces[arm] = {field: data[field] for field in ("time_s", "persistence_score", "forecast_score",
                           "support_loss_onset", "supporting_fingers", "yaw_deg", "has_dropped", "turn_scale")}
            if arm == "nominal":
                gate = data["observer_eligible"] if "observer_eligible" in data else data["armed_for_alarm"]
    fig = Figure(figsize=(10.4, 9.0), layout="constrained")
    axes = fig.subplots(5, 1, sharex=True)
    reference = traces["nominal"]
    frames = np.arange(len(reference["time_s"]))
    for ax, arm, ylabel in zip(axes, SCORED, ("Persistencia (N)", "Puntuación C")):
        score = reference[f"{arm}_score"]
        ax.plot(frames, score, color=COLORS[arm], alpha=.3)
        ax.plot(frames, np.where(gate, score, np.nan), color=COLORS[arm])
        if thresholds[arm] is not None:
            ax.axhline(thresholds[arm], color=COLORS[arm], linestyle=":", label="Umbral bloqueado")
        alarm = selected[arm]["first_alarm_frame"]
        if alarm:
            ax.axvline(int(alarm), color=COLORS[arm], linestyle="--", label="Alarma aplicada")
        for frame in frames[reference["support_loss_onset"]]:
            ax.axvline(frame, color=".45", alpha=.55, linewidth=1)
        ax.set_ylabel(ylabel + "\ntrayectoria nominal")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, loc="upper right", ncols=2)
    for arm, data in traces.items():
        options = {"color": COLORS[arm], "label": LABELS[arm], "linewidth": 1.6}
        axes[2].step(frames, data["supporting_fingers"], where="post", **options)
        axes[3].plot(frames, data["yaw_deg"], **options)
        drop = np.flatnonzero(data["has_dropped"])
        if drop.size:
            axes[2].scatter(drop[0], data["supporting_fingers"][drop[0]], marker="x", s=48,
                            linewidths=1.7, color=COLORS[arm], zorder=5)
        if arm != "nominal":
            axes[4].step(frames, data["turn_scale"], where="post", **options)
    axes[2].axhline(2, color=".4", linewidth=1, linestyle=":")
    axes[2].axvline(onset + RECOVERY_STEPS, color=".4", linewidth=1, linestyle="--")
    axes[2].set_ylabel("Dedos en apoyo")
    axes[3].axhspan(TARGET_DEG - TARGET_TOLERANCE_DEG, TARGET_DEG + TARGET_TOLERANCE_DEG,
                    color="#dcebe1", alpha=.8)
    axes[3].set_ylabel("Giro relativo (°)")
    axes[4].set_ylabel("Escala de giro")
    axes[4].set_xlabel("Fotograma  ·  40 ms por paso")
    axes[2].legend(frameon=False, loc="upper right", ncols=4)
    for ax in axes:
        ax.axvspan(onset, onset + pulse_steps, color="#ddc3ab", alpha=.45)
        ax.set_xlim(14, frames[-1])
        ax.grid(axis="y", alpha=.16)
    fig.suptitle(f"Semilla {seed} · pulso {CASE_LABELS[case]} · fricción 1,00\n"
                 "Pulso sombreado en beige   |   Pérdidas nominales en gris   |   Caídas marcadas con ×")
    fig.savefig(output / f"{name}-by-frame.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    plot_summary(args.run, report)
    folder = args.run / "mu-1.00"
    with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    examples = choose_examples(rows)
    for name, key in examples.items():
        plot_example(args.run, folder, key, rows, report["thresholds"], name)
    (args.run / "examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
