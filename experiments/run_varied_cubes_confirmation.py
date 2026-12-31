"""Compare the networks retrained on varied cubes with the earlier ones, on cubes kept out of training.

explore: used seeds, before writing any rule.
freeze:  write the protocol, rules and hashes before opening the new seeds.
run:     simulate the frozen protocol once. --seeds repeats it on used seeds, for checks only.
"""

import argparse
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import FRICTIONS, read_json, write_json, write_rows
from run_new_cubes import CONFIRM_CUBES, CUBES, FORCES, GROUPS, NOMINAL_MASS_G, NOMINAL_SIDE_CM, DvController, count, set_cube
from run_touch_generalization import Bootstrap
from train_varied_cubes import MASS_GAP, MASS_SCALE, NOMINAL_SHARE, RESERVED_MASSES, RESERVED_SIDES_CM, SIDE_CM, SIDE_GAP_CM
from train_yaw_estimator import Bench, DegradedYaw, YawController, spread, trial_noise


SEEDS = tuple(range(27000, 27256))
EXPLORE_SEEDS = tuple(range(21500, 21524))   # Already opened.
# arm: (networks, alarm, yaw)
ARMS = {"continue": ("new", None, "exact"), "dv": ("new", "dv", "exact"), "old": ("old", "touch", "estimate"),
        "new": ("new", "touch", "estimate"), "new_exact_yaw": ("new", "touch", "exact")}
ALL_GROUPS = {**GROUPS, "nominal": ("nominal",)}
TESTED = ("other_size", "other_weight")
# rule: (groups, metric, trials, reference arm, limit in points, whether the difference must stay below it), always for the new arm
RULES = {"falls_as_good_as_dv": (TESTED, "fell", "pushed", "dv", 1., True),
         "falls_not_worse_than_old": (TESTED, "fell", "pushed", "old", 1., True),
         "more_turns_than_old": (TESTED, "goal_reached", "pushed", "old", 0., False),
         "turns_close_to_exact_yaw": (TESTED, "goal_reached", "pushed", "new_exact_yaw", -5., False),
         "fewer_false_alarms_than_old": (TESTED, "alarmed", "control", "old", 0., True),
         "nominal_falls_not_worse": (("nominal",), "fell", "pushed", "old", 1., True),
         "nominal_turns_not_worse": (("nominal",), "goal_reached", "pushed", "old", -5., False)}
LEVEL = 1 - .05 / sum(len(rule[0]) for rule in RULES.values())


def block(args, job):
    friction, seeds = job
    benches, rows = {}, []
    for name, alarm, model in (("old", args.old_alarm, args.old_model), ("new", args.alarm, args.model)):
        own = copy(args)
        own.alarm = alarm
        benches[name] = Bench(own, friction, [model])
    for cube in args.cubes:
        for bench in benches.values():
            set_cube(bench.env.unwrapped, *CUBES[cube])
        for seed in seeds:
            for i, (name, force) in enumerate(args.forces.items()):
                for arm, (networks, alarm, yaw) in ARMS.items():
                    bench = benches[networks]
                    source = bench.estimators[0].restart() if yaw == "estimate" else DegradedYaw()
                    row = bench.run(seed, force, source, trial_noise(seed, friction, 800 + i), alarm is not None,
                                    DvController if alarm == "dv" else YawController)[0]
                    rows.append({"cube": cube, "force": name, "arm": arm, **row, "alarmed": row["alarm_frame"] is not None})
    return rows


def summarize(rows, seeds, cubes):
    bootstrap = Bootstrap(seeds)
    table = {(row["seed"], row["friction"], row["force"], row["cube"], row["arm"]): row for row in rows}
    groups = {**ALL_GROUPS, **{cube: (cube,) for cube in cubes}}

    def compare(group, metric, trials, ref, level=.95):
        keys = sorted({key[:4] for key in table if key[3] in groups[group] and (key[2] == "control") == (trials == "control")})
        return bootstrap([key[0] for key in keys], [float(table[(*key, "new")][metric]) - float(table[(*key, ref)][metric]) for key in keys], level)

    tests, confirmed = {}, {}
    for name, (own, metric, trials, ref, limit, below) in RULES.items():
        for group in own:
            result = compare(group, metric, trials, ref, LEVEL)
            tests[f"{group}: {name}"] = {**result, "limit_pp": limit}
            confirmed[f"{group}: {name}"] = result["interval_pp"][1] < limit if below else result["interval_pp"][0] > limit
    return {"confirmed": confirmed, "tests": tests,
            "groups": {name: {arm: count([row for row in rows if row["cube"] in own and row["arm"] == arm]) for arm in ARMS} for name, own in groups.items()},
            "differences": {group: {f"new minus {ref}": {metric: compare(group, metric, "pushed", ref) for metric in ("fell", "goal_reached")}
                                    for ref in ARMS if ref != "new"} for group in groups}}


def show(summary):
    for name, arms in summary["groups"].items():
        print(name, {arm: (own["falls"], own["goals"], own["control_alarms"], own["early_alarms"], round(own["final_estimate_error_deg"] or 0, 1))
                     for arm, own in arms.items()})
    for name, own in summary["tests"].items():
        print(summary["confirmed"][name], name, own)


def explore(args):
    rows = spread(args, block, EXPLORE_SEEDS, 1)
    args.frozen.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, EXPLORE_SEEDS, args.cubes)
    write_json(args.frozen / "explore.json", {"seeds": EXPLORE_SEEDS, "forces": FORCES, "groups": summary["groups"]})
    print("cube: arm (falls, turns, false alarms in controls, alarms before the force, final yaw error)")
    show(summary)


def freeze(args):
    files = {"maneuver": args.maneuver, "alarm": args.alarm / "touch_alarm-multidirection.pt", "alarm_threshold": args.alarm / "offline.json",
             "estimator": args.model, "old_alarm": args.old_alarm / "touch_alarm-multidirection.pt",
             "old_alarm_threshold": args.old_alarm / "offline.json", "old_estimator": args.old_model}
    protocol = {
        "seeds": SEEDS, "frictions": FRICTIONS, "forces": args.forces, "groups": ALL_GROUPS,
        "arms": {arm: dict(zip(("networks", "alarm", "yaw"), spec)) for arm, spec in ARMS.items()},
        "cubes": {name: {"side_cm": NOMINAL_SIDE_CM * CUBES[name][0], "mass_g": NOMINAL_MASS_G * CUBES[name][1]} for name in args.cubes},
        "training_cubes": {"side_cm": SIDE_CM, "mass_scale_log_uniform": MASS_SCALE, "nominal_share": NOMINAL_SHARE,
                           "never_within_cm_of_sides": [SIDE_GAP_CM, RESERVED_SIDES_CM], "never_within_share_of_mass_scales": [MASS_GAP, RESERVED_MASSES]},
        "rules": {f"{group}: {name}": f"{metric} in {trials} trials, new minus {ref}, {'upper bound below' if below else 'lower bound above'} {limit:+} points"
                  for name, (own, metric, trials, ref, limit, below) in RULES.items() for group in own},
        "descriptive": "Extreme sizes, single cubes, estimate error and every other difference", "interval_level": LEVEL,
        "falls": "Within the trial or one second later", "stopping": "One run, no interim look",
        "sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}}
    with (args.frozen / "protocol.json").open("x") as file:
        json.dump(protocol, file, indent=2)
    print(json.dumps(protocol["rules"], indent=1))


def plot(output, summary):
    labels = {"nominal": "Original\n5 cm, 71 g", "side_4.0": "4 cm", "side_4.5": "4,5 cm", "side_5.5": "5,5 cm", "side_6.0": "6 cm",
              "mass_half": "Mitad\nde peso", "mass_double": "Doble\nde peso"}
    cubes = ("nominal", "mass_half", "mass_double", "side_4.5", "side_5.5", "side_4.0", "side_6.0")
    fig = Figure(figsize=(16, 4.8), layout="constrained")
    styles = (("continue", "Sin maniobra", "#cbd5e1"), ("dv", "Δv y ángulo exacto", "#64748b"),
              ("old", "Redes anteriores", "#99d5cc"), ("new", "Redes con cubos variados", "#0f766e"))
    axes, x = fig.subplots(1, 3), np.arange(len(cubes))
    panels = (("falls", "trials", "Caídas (%)"), ("goals", "trials", "Giros exitosos (%)"), ("control_alarms", "controls", "Falsas alarmas sin empuje (%)"))
    for ax, (metric, total, title) in zip(axes, panels):
        for i, (arm, name, color) in enumerate(styles):
            own = [summary["groups"][cube][arm] for cube in cubes]
            ax.bar(x + (i - 1.5) * .2, [100 * item[metric] / item[total] for item in own], .2, label=name, color=color)
        ax.set_ylabel(title)
        ax.set_xticks(x, [labels[cube] for cube in cubes], fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper center")
    fig.savefig(output / "falls-goals-and-false-alarms.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("explore", "freeze", "run"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--old-alarm", type=Path, default=Path("results/multidirection-alarm-v1"))
    parser.add_argument("--old-model", type=Path, default=Path("results/estimated-yaw-v1/yaw-estimator.pt"))
    parser.add_argument("--alarm", type=Path, default=Path("results/varied-cubes-v1"))
    parser.add_argument("--model", type=Path, default=Path("results/varied-cubes-v1/yaw-estimator.pt"))
    parser.add_argument("--frozen", type=Path, default=Path("results/varied-cubes-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/varied-cubes-confirmation-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    known = read_json(args.old_model.parent / "protocol.json")["forces"]
    args.forces, args.cubes = {name: (tuple(known[name][0]), tuple(known[name][1])) for name in FORCES}, CONFIRM_CUBES
    if args.phase != "run":
        {"explore": explore, "freeze": freeze}[args.phase](args)
        return
    frozen = read_json(args.frozen / "protocol.json")
    files = {"maneuver": args.maneuver, "alarm": args.alarm / "touch_alarm-multidirection.pt", "alarm_threshold": args.alarm / "offline.json",
             "estimator": args.model}
    for name, path in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen["sha256"][name], f"{name} changed after freezing"
    seeds = list(args.seeds or frozen["seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = spread(args, block, seeds, 1)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(args.cubes) * len(args.forces) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds, args.cubes)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary)
    show(summary)


if __name__ == "__main__":
    main()
