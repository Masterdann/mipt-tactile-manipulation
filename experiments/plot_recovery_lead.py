"""Plot the common-cohort drop comparison and a matched timing example."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from run_closed_loop import DROP_DEPTH_M
from run_recovery_lead import LEADS, PRIMARY_LEADS


COLORS = ("#59636d", "#425a83", "#aa5c11", "#127963")
CASE_LABELS = {"lateral": "lateral", "upward": "ascendente", "outward": "hacia fuera"}


def plot_results(output, report):
    common = report["common_0_to_8"]
    leads = [int(lead) for lead in common]
    positions = np.arange(len(leads))
    fig = Figure(figsize=(10.8, 4.4), layout="constrained")
    counts, estimates = fig.subplots(1, 2)
    avoided = [row["drops_avoided"] for row in common.values()]
    early = [row["avoided_at_or_before_pulse"] for row in common.values()]
    later = [total - first for total, first in zip(avoided, early)]
    caused = [-row["new_drops"] for row in common.values()]
    counts.bar(positions, early, color=COLORS[3], label="Evitadas al inicio del pulso o antes")
    bars = counts.bar(positions, later, bottom=early, color=COLORS[1], label="Evitadas tras empezar el pulso")
    counts.bar_label(bars, labels=[str(n) for n in avoided], padding=3)
    if any(caused):
        bars = counts.bar(positions, caused, color=COLORS[2], label="Caídas nuevas")
        counts.bar_label(bars, labels=[str(abs(n)) if n else "" for n in caused], padding=3)
    counts.axhline(0, color=".5", linewidth=1)
    counts.yaxis.set_major_locator(MaxNLocator(integer=True))
    counts.set_ylabel("Ensayos pareados")
    counts.legend(frameon=False, loc="best")
    low, high = counts.get_ylim()
    counts.set_ylim(low - max(1, abs(low) * .12), high + max(1, high * .22))
    values = [row["paired_drop_effect"] for row in common.values()]
    means = [-row["delta"] for row in values]
    high, low = -np.array([row["seed_cluster_ci_95"] for row in values]).T
    estimates.vlines(positions, low, high, color=COLORS[1], lw=1.6)
    estimates.scatter(positions, means, color=COLORS[1], s=27)
    estimates.axhline(0, color=".5", linewidth=1, linestyle="--")
    estimates.set_ylabel("Reducción neta de caídas (puntos porcentuales)")
    estimates.yaxis.set_major_formatter(PercentFormatter(1, symbol=""))
    for axis in (counts, estimates):
        axis.set_xticks(positions, [str(40 * lead) for lead in leads])
        axis.set_xlabel("Adelanto respecto a la pérdida nominal (ms)")
        axis.grid(axis="y", alpha=.2)
    pairs = common["0"]["pairs"]
    fig.suptitle(f"Efecto del adelanto de la maniobra · {pairs} trayectorias comunes")
    fig.savefig(output / "drop-effects-by-lead.png", dpi=160)


def episode_rows(folder):
    with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def choose_example(output, summary, *, after_pulse=False):
    effects = summary["overall"]["common_0_to_8"]
    leads = sorted((int(key) for key in effects if key != "0"),
                   key=lambda lead: (effects[str(lead)]["drops_avoided"] - effects[str(lead)]["new_drops"], -lead),
                   reverse=True)
    for coefficient in ("1.00", *[value for value in summary["by_coefficient"] if value != "1.00"]):
        folder = output / f"mu-{coefficient}"
        table = {(row["seed"], row["condition"], row["method"]): row for row in episode_rows(folder)}
        for lead in leads:
            method = f"lead-{lead:02}"
            for (seed, case, arm), row in table.items():
                if arm != method or row["drop_avoided"] != "True":
                    continue
                if after_pulse and row["scheduled_at_or_before_pulse"] != "False":
                    continue
                nominal = table[seed, case, "nominal"]
                simultaneous = table.get((seed, case, "lead-00"))
                if simultaneous is not None and simultaneous["dropped"] == "True":
                    selected = [nominal, simultaneous, row]
                    middle = next((table[seed, case, f"lead-{other:02}"] for other in (3, 5, 1, 2, 8)
                                   if 0 < other < lead and (seed, case, f"lead-{other:02}") in table), None)
                    if middle is not None:
                        selected.insert(2, middle)
                    return coefficient, folder, selected
    return None


def plot_example(output, example, filename):
    coefficient, folder, rows = example
    baseline = rows[0]
    target = int(baseline["nominal_loss_frame"])
    pulse = int(baseline["pulse_start_action"]) - target
    duration = int(baseline["pulse_duration_steps"])
    fig = Figure(figsize=(10.1, 7.7), layout="constrained")
    support, height, turn = axes = fig.subplots(3, 1, sharex=True)
    for row, color in zip(rows, COLORS, strict=False):
        with np.load(folder / row["trace"]) as data:
            frame = data["frames_from_nominal_loss"]
            label = "Sin corrección" if row["method"] == "nominal" else f"{40 * int(row['planned_lead_frames'])} ms"
            support.step(frame, data["supporting_fingers"], where="post", label=label, color=color, lw=1.7)
            height.plot(frame, 100 * data["height_above_palm_m"], color=color, lw=1.7)
            turn.step(frame, data["turn_scale"], where="post", color=color, lw=1.7)
            confirmed = np.flatnonzero(data["drop_confirmed_at_frame"])
            if confirmed.size:
                at = confirmed[0]
                height.scatter(frame[at], 100 * data["height_above_palm_m"][at], marker="x", s=38, color=color, zorder=5)
            if row["scheduled_frame"]:
                at = int(row["scheduled_frame"]) - target
                turn.axvline(at, color=color, linestyle=":", lw=1.1)
    support.axhline(2, color=".5", linewidth=1, linestyle=":")
    support.legend(frameon=False, loc="best", ncols=4)
    support.set_ylabel("Dedos en apoyo")
    support.yaxis.set_major_locator(MaxNLocator(integer=True))
    height.axhline(-100 * DROP_DEPTH_M, color=".5", linewidth=1, linestyle=":")
    height.set_ylabel("Altura relativa\na la palma (cm)")
    turn.set_ylabel("Escala de giro")
    turn.set_xlabel("Fotogramas respecto a la pérdida nominal · 40 ms por paso")
    for axis in axes:
        axis.axvline(0, color=".4", linewidth=1.1, linestyle="--")
        axis.axvspan(pulse, pulse + duration, color="#ddc3ab", alpha=.38)
        axis.set_xlim(max(-target, min(-14, pulse - 3)), min(85 - target, 32))
        axis.grid(axis="y", alpha=.17)
    case = CASE_LABELS[baseline["condition"]]
    coeff = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {baseline['seed']} · pulso {case} · fricción {coeff}\n"
                 "Pulso sombreado en beige · Caídas confirmadas marcadas con ×")
    fig.savefig(output / filename, dpi=160)


def phase_breakdown(output, coefficients):
    by_lead = {lead: {} for lead in LEADS}
    for coefficient in coefficients:
        for row in episode_rows(output / f"mu-{coefficient}"):
            if row["planned_lead_frames"]:
                lead = int(row["planned_lead_frames"])
                by_lead[lead][coefficient, row["seed"], row["condition"]] = row
    primary = set.intersection(*(set(by_lead[lead]) for lead in PRIMARY_LEADS))

    def counts(rows, before):
        group = [row for row in rows if row["scheduled_at_or_before_pulse"] == str(before)]
        return {"trials": len(group), "nominal_drops": sum(row["reference_dropped"] == "True" for row in group),
                "avoided": sum(row["drop_avoided"] == "True" for row in group),
                "new": sum(row["new_drop"] == "True" for row in group)}

    return {
        name: {str(lead): {"at_or_before_pulse": counts(group, True), "after_pulse_started": counts(group, False)}
               for lead, group in scope.items()}
        for name, scope in (
            ("common_0_to_8", {lead: [by_lead[lead][key] for key in primary] for lead in PRIMARY_LEADS}),
            ("all_eligible_by_lead", {lead: list(rows.values()) for lead, rows in by_lead.items()}),
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    plot_results(args.run, summary["overall"])
    (args.run / "timing-by-pulse-phase.json").write_text(
        json.dumps(phase_breakdown(args.run, summary["by_coefficient"]), indent=2) + "\n", encoding="utf-8")
    examples = {}
    for name in ("recovery-lead", "after-pulse"):
        example = choose_example(args.run, summary, after_pulse=name == "after-pulse")
        if example is not None:
            plot_example(args.run, example, f"{name}-by-frame.png")
            coefficient, _, rows = example
            examples[name] = {"coefficient": coefficient, "rows": rows}
    (args.run / "example.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
