"""Export frame-level summaries for the primary matched load comparison."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


COLORS = {"low": "#a54122", "high": "#216e79"}
LABELS = {"low": "Carga baja", "high": "Carga alta"}
ARMS = {"continue": "Seguir girando", "intervene": "Reajustar"}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_frames(run):
    matches = [row for row in read_rows(run / "matched-load-pairs.csv") if row["window"] == "w1"]
    matched = {
        (int(row[f"{band}_seed"]), float(row["friction"]), band)
        for row in matches for band in COLORS
    }

    def selected(row):
        return row["window"] == "w1" and (int(row["seed"]), float(row["friction"]), row["load_band"]) in matched

    loads, drops = defaultdict(list), defaultdict(list)
    for row in filter(selected, read_rows(run / "alarm-frames.csv")):
        loads[row["load_band"], int(row["offset"]) + 1].append(float(row["digit_peak_sum_n"]))
    for row in filter(selected, read_rows(run / "pairs.csv")):
        pulse = int(row["pulse_action"])
        for arm in ARMS:
            with np.load(run / row[f"trace_{arm}"]) as trace:
                drops[row["load_band"], arm].append(trace["drop_confirmed_at_frame"][pulse:pulse + 41])

    fig = Figure(figsize=(10.5, 4), layout="constrained")
    tactile_ax, drop_ax = fig.subplots(1, 2)
    frame_table = []
    for band, color in COLORS.items():
        tactile_frames = sorted(frame for group, frame in loads if group == band)
        lower, median, upper = np.array([
            np.quantile(loads[band, frame], [0.25, 0.5, 0.75]) for frame in tactile_frames
        ]).T
        tactile_ax.plot(tactile_frames, median, "o-", label=LABELS[band], color=color)
        tactile_ax.fill_between(tactile_frames, lower, upper, color=color, alpha=0.16)
        for frame, q1, med, q3 in zip(tactile_frames, lower, median, upper):
            frame_table.append(dict(band=band, frame_from_pulse=frame, measure="tactile_peak_sum_n",
                                    arm="shared", n=len(loads[band, frame]), value=med, q1=q1, q3=q3))
        for arm, label in ARMS.items():
            rate = np.mean(drops[band, arm], axis=0)
            drop_ax.step(np.arange(len(rate)), 100 * rate, where="post", color=color,
                         linestyle="-" if arm == "continue" else "--", label=f"{LABELS[band]} · {label}")
            for frame, fraction in enumerate(rate):
                frame_table.append(dict(band=band, frame_from_pulse=frame, measure="confirmed_drop_fraction",
                                        arm=arm, n=len(drops[band, arm]), value=fraction, q1="", q3=""))

    tactile_ax.set(xticks=tactile_frames, ylabel="Suma de picos táctiles (N)", title="Tacto antes de actuar")
    drop_ax.set(ylabel="Caídas confirmadas (%)", title="Caídas acumuladas")
    for ax in (tactile_ax, drop_ax):
        ax.axvline(1, color="0.5", linestyle=":", linewidth=1)
        ax.set_xlabel("Cuadros desde el pulso (alarma en +1)")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Giro entre 1° y 2° · {len(matches)} comparaciones entre cargas")
    fig.savefig(run / "kinematic-window-by-frame.png", dpi=170)
    with (run / "matched-frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=frame_table[0].keys())
        writer.writeheader()
        writer.writerows(frame_table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/kinematic-window-intervention-v1"))
    plot_frames(parser.parse_args().run)
