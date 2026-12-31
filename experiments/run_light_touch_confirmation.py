"""Confirm on new seeds whether a light grip helps and whether the touch-only alarm adds to it.

2 x 2 design (light grip, touch-triggered regrasp) plus the simulator-pose Δv alarm as reference.
The detector and its threshold come frozen from run_touch_loop_pilot.py.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import FRICTIONS, read_json, write_json, write_rows
from run_touch_loop_pilot import BOOT_SEED, PROFILES, RAMPS, run_shard


SEEDS = tuple(range(10700, 11084))
ARMS = ("continue", "light_grip", "touch", "light_touch", "dv")
BOOTS = 20000
PRIMARY = {"light_grip_effect": ("light_grip", "continue"), "touch_added_to_light_grip": ("light_touch", "light_grip")}
SECONDARY = {"touch_effect": ("touch", "continue"), "dv_effect": ("dv", "continue"), "touch_vs_dv": ("touch", "dv"),
             "light_grip_vs_dv": ("light_grip", "dv"), "light_grip_vs_touch": ("light_grip", "touch"),
             "both_vs_continue": ("light_touch", "continue")}
METRICS = ("dropped", "goal_reached", "low_support_frames")


def protocol(model, frozen):
    return {
        "seeds": SEEDS, "frictions": FRICTIONS, "profiles_n": PROFILES, "arms": ARMS,
        "detector": frozen["touch"], "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "light_touch": "Light grip from frame 15 throughout. The touch alarm reads its own trajectory and starts the same "
                       "regrasp, whose closure adds to the light grip.",
        "primary_metric": "Falls over both ramps and three frictions, paired by seed, friction and ramp",
        "primary_contrasts": PRIMARY, "secondary_contrasts": SECONDARY,
        "rule": "Each primary contrast is confirmed if its two-sided 97.5% seed-clustered interval excludes zero "
                "(Bonferroni for two contrasts). Secondary intervals are 95% and descriptive.",
        "stopping": "One run with all the seeds. No interim look.", "bootstrap": {"reps": BOOTS, "seed": BOOT_SEED},
    }


def summarize(rows, seeds):
    sample = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(BOOTS, len(seeds)))
    index = {seed: i for i, seed in enumerate(seeds)}

    def block(selected):
        table = {metric: {} for metric in METRICS}
        for row in selected:
            for metric in METRICS:
                table[metric][row["arm"], row["seed"], row["friction"], row["profile"]] = float(row[metric])
        keys = sorted({key[1:] for key in table["dropped"]})
        cluster = np.array([index[key[0]] for key in keys])
        values = {m: {arm: np.array([table[m][(arm, *key)] for key in keys]) for arm in ARMS} for m in METRICS}

        def interval(delta, level):
            means = np.bincount(cluster, weights=delta, minlength=len(seeds))[sample].sum(axis=1) / len(keys)
            return np.quantile(means, [(1 - level) / 2, (1 + level) / 2]).tolist()

        def compare(test, ref, level):
            result = {"interval_level": level}
            for metric in METRICS:
                delta = values[metric][test] - values[metric][ref]
                result[metric] = {"delta": float(delta.mean()), "interval": interval(delta, level)}
            delta = values["dropped"][test] - values["dropped"][ref]
            result["falls_avoided"], result["falls_new"] = int((delta < 0).sum()), int((delta > 0).sum())
            return result

        drop = values["dropped"]
        interaction = drop["light_touch"] - drop["light_grip"] - drop["touch"] + drop["continue"]
        arms = {}
        for arm in ARMS:
            own = [row for row in selected if row["arm"] == arm]
            arms[arm] = {"trials": len(own), "falls": int(drop[arm].sum()),
                         "goals": int(values["goal_reached"][arm].sum()),
                         "maneuvers": sum(row["alarm_frame"] is not None for row in own),
                         "mean_low_support_frames": float(values["low_support_frames"][arm].mean())}
        return {"arms": arms, "falls_in_every_arm": int(np.all([drop[arm] for arm in ARMS], axis=0).sum()),
                "falls_in_any_arm": int(np.any([drop[arm] for arm in ARMS], axis=0).sum()),
                "primary": {name: compare(*pair, .975) for name, pair in PRIMARY.items()},
                "secondary": {name: compare(*pair, .95) for name, pair in SECONDARY.items()},
                "interaction": {"delta": float(interaction.mean()), "interval_95": interval(interaction, .95)}}

    ramps = [row for row in rows if row["profile"] in RAMPS]
    main_block = block(ramps)
    return {
        "both_ramps": main_block,
        "confirmed": {name: bool(result["dropped"]["interval"][1] < 0 or result["dropped"]["interval"][0] > 0)
                      for name, result in main_block["primary"].items()},
        "by_profile": {case: block([row for row in rows if row["profile"] == case]) for case in PROFILES},
        "by_friction": {f"{mu:.2f}": block([row for row in ramps if row["friction"] == mu]) for mu in FRICTIONS},
    }


def plot(output, summary):
    names = ("Continuar", "Cierre leve", "Aviso táctil", "Cierre leve\n+ táctil", "Δv (pose)")
    fig = Figure(figsize=(10, 4), layout="constrained")
    for ax, (case, title) in zip(fig.subplots(1, 2), (("ramp", "Rampa de 320 ms"), ("ramp20", "Rampa de 800 ms"))):
        arms = summary["by_profile"][case]["arms"]
        ax.bar_label(ax.bar(names, [arms[arm]["falls"] for arm in ARMS],
                            color=["#94a3b8", "#0f766e", "#94a3b8", "#0f766e", "#94a3b8"]))
        ax.set_title(title)
        ax.set_ylabel(f"Caídas de {arms['continue']['trials']}")
        ax.margins(y=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-by-arm.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/light-touch-confirmation-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Two seeds outside the cohort")
    args = parser.parse_args()
    seeds = (10592, 10593) if args.smoke else SEEDS
    model = args.pilot / "touch_ensemble.npz"
    frozen = read_json(args.pilot / "frozen-before-pilot.json")["detectors"]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", protocol(model, frozen))
    jobs = [(mu, seeds[i:i + 24], ARMS, {}) for i in range(0, len(seeds), 24) for mu in FRICTIONS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for number, (new, traces) in enumerate(pool.map(partial(run_shard, args.source, frozen, model), jobs), 1):
            rows.extend(new)
            np.savez_compressed(args.output / f"traces-{number:02}.npz", **traces, **{
                key: np.array([str(row[key]) for row in new]) for key in ("seed", "friction", "profile", "arm")})
            print(f"{number}/{len(jobs)} blocks", flush=True)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(PROFILES) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary)
    print(json.dumps(summary["confirmed"]))


if __name__ == "__main__":
    main()
