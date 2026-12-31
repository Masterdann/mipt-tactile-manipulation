"""Test the frozen touch alarm, yaw estimator and maneuver, without retraining, on cubes of another size and weight.

explore: many cubes on used seeds, to choose the cubes of the confirmation.
freeze:  write the protocol, rules and hashes before opening the new seeds.
run:     simulate the frozen protocol once. --seeds repeats it on used seeds, for checks only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import FRICTIONS, read_json, write_json, write_rows
from run_touch_generalization import Bootstrap
from train_yaw_estimator import Bench, DegradedYaw, YawController, spread, trial_noise


SEEDS = tuple(range(26000, 26256))
EXPLORE_SEEDS = tuple(range(21500, 21512))   # Already opened.
FORCES = ("control", "ramp", "ramp20", "y+_same", "x+up_same")
NOMINAL_SIDE_CM, NOMINAL_MASS_G = 5., 70.875
# name: (scale of the side, scale of the mass)
CUBES = {"nominal": (1., 1.), "side_4.0": (.8, 1.), "side_4.5": (.9, 1.), "side_5.5": (1.1, 1.), "side_6.0": (1.2, 1.),
         "mass_half": (1., .5), "mass_1.5": (1., 1.5), "mass_double": (1., 2.),
         "small_light": (.9, .9 ** 3), "large_heavy": (1.1, 1.1 ** 3)}
# arm: (alarm, yaw)
ARMS = {"continue": (None, "exact"), "dv": ("dv", "exact"), "touch": ("touch", "exact"), "sightless": ("touch", "estimate")}
CONFIRM_CUBES = ("nominal", "side_4.5", "side_5.5", "mass_half", "mass_double", "side_4.0", "side_6.0")
GROUPS = {"other_size": ("side_4.5", "side_5.5"), "other_weight": ("mass_half", "mass_double"), "extreme_size": ("side_4.0", "side_6.0")}
MARGIN_PP, GOAL_MARGIN_PP, LEVEL = 1., 5., 1 - .05 / 8
# name: (metric, reference arm, limit in points, whether the difference must stay below it), for the sightless arm in each tested group
TESTED = ("other_size", "other_weight")
RULES = {"fewer_falls_than_continue": ("fell", "continue", 0., True), "falls_as_good_as_dv": ("fell", "dv", MARGIN_PP, True),
         "more_turns_than_continue": ("goal_reached", "continue", 0., False),
         "turns_close_to_exact_yaw": ("goal_reached", "touch", -GOAL_MARGIN_PP, False)}
CUBE_FIELDS = ("geom_size", "geom_rbound", "geom_aabb", "bvh_aabb", "body_mass", "body_inertia", "body_subtreemass", "body_invweight0",
               "dof_invweight0", "dof_M0")


class DvController(YawController):
    """The same maneuver started by the fixed velocity-change alarm, which reads the exact cube pose."""

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        score, _ = super().alarm_decision(gate, speed, tactile, peaks, yaw, position)
        return score, bool(gate and self.velocity_changes[-1] >= self.threshold)


def set_cube(raw, size, mass):
    """Recompile the scene with another cube and copy what depends on it. The nominal cube leaves every value as it was."""
    spec = mujoco.MjSpec.from_file(raw.fullpath)
    cube, inner = spec.geom("object"), spec.geom("object_hidden")
    cube.size, inner.size, cube.density = cube.size * size, inner.size * size, cube.density * mass / size ** 3
    model = spec.compile()
    for name in CUBE_FIELDS:
        getattr(raw.model, name)[:] = getattr(model, name)
    body = raw.model.body("object")
    np.testing.assert_allclose((body.mass[0], raw.model.geom("object").size[0]), (NOMINAL_MASS_G / 1000 * mass, NOMINAL_SIDE_CM / 200 * size))


def block(args, job):
    friction, seeds = job
    bench, rows = Bench(args, friction, [args.model / "yaw-estimator.pt"]), []
    for cube in args.cubes:
        set_cube(bench.env.unwrapped, *CUBES[cube])
        for seed in seeds:
            for i, (name, force) in enumerate(args.forces.items()):
                for arm, (alarm, yaw) in ARMS.items():
                    source = bench.estimators[0].restart() if yaw == "estimate" else DegradedYaw()
                    row = bench.run(seed, force, source, trial_noise(seed, friction, 800 + i), alarm is not None,
                                    DvController if alarm == "dv" else YawController)[0]
                    rows.append({"cube": cube, "force": name, "arm": arm, **row})
    return rows


def count(rows):
    held = [row for row in rows if not row["fell"]]
    pushed = [row for row in rows if row["force"] != "control"]
    delays = [row["alarm_frame"] - row["force_start"] for row in pushed if row["alarm_frame"] is not None]
    return {"trials": len(pushed), "falls": sum(row["fell"] for row in pushed), "goals": sum(row["goal_reached"] for row in pushed),
            "alarms": len(delays), "early_alarms": sum(delay <= 0 for delay in delays), "median_delay": float(np.median(delays)) if delays else None,
            "controls": len(rows) - len(pushed), "control_alarms": sum(row["alarm_frame"] is not None for row in rows if row["force"] == "control"),
            "control_falls": sum(row["fell"] for row in rows if row["force"] == "control"),
            "final_estimate_error_deg": float(np.mean([abs(row["final_estimate_error_deg"]) for row in held])) if held else None,
            "final_estimate_bias_deg": float(np.mean([row["final_estimate_error_deg"] for row in held])) if held else None}


def tabulate(rows, cubes):
    return {cube: {arm: count([row for row in rows if row["cube"] == cube and row["arm"] == arm]) for arm in ARMS} for cube in cubes}


def explore(args):
    rows = spread(args, block, EXPLORE_SEEDS, 1)
    write_rows(args.output.with_name(args.output.name + "-explore.csv"), rows)
    table = tabulate(rows, args.cubes)
    args.frozen.mkdir(parents=True, exist_ok=True)
    write_json(args.frozen / "explore.json", {"seeds": EXPLORE_SEEDS, "forces": FORCES, "cubes": CUBES, "arms": table})
    for cube, arms in table.items():
        print(cube, {arm: (own["falls"], own["goals"], own["alarms"], own["early_alarms"], own["control_alarms"], own["control_falls"],
                           round(own["final_estimate_error_deg"], 1), round(own["final_estimate_bias_deg"], 1)) for arm, own in arms.items()})


def summarize(rows, seeds, cubes):
    bootstrap = Bootstrap(seeds)
    table = {(row["seed"], row["friction"], row["force"], row["cube"], row["arm"]): row for row in rows}
    groups = {**{name: own for name, own in GROUPS.items()}, **{cube: (cube,) for cube in cubes}}
    keys = {name: sorted({key[:4] for key in table if key[3] in own and key[2] != "control"}) for name, own in groups.items()}

    def compare(group, metric, test, ref, level=.95):
        return bootstrap([key[0] for key in keys[group]],
                         [float(table[(*key, test)][metric]) - float(table[(*key, ref)][metric]) for key in keys[group]], level)

    tests, confirmed = {}, {}
    for group in TESTED:
        for name, (metric, ref, limit, below) in RULES.items():
            result = compare(group, metric, "sightless", ref, LEVEL)
            tests[f"{group}: {name}"] = {**result, "limit_pp": limit}
            confirmed[f"{group}: {name}"] = result["interval_pp"][1] < limit if below else result["interval_pp"][0] > limit
    pairs = (("sightless", "continue"), ("sightless", "dv"), ("sightless", "touch"), ("touch", "dv"))
    return {"confirmed": confirmed, "tests": tests, "cubes": tabulate(rows, cubes),
            "groups": {name: {arm: count([row for row in rows if row["cube"] in own and row["arm"] == arm]) for arm in ARMS} for name, own in GROUPS.items()},
            "differences": {group: {f"{test} minus {ref}": {metric: compare(group, metric, test, ref) for metric in ("fell", "goal_reached")}
                                    for test, ref in pairs} for group in groups}}


def plot(output, summary):
    labels = {"nominal": "Original\n5 cm, 71 g", "side_4.0": "4 cm", "side_4.5": "4,5 cm", "side_5.5": "5,5 cm", "side_6.0": "6 cm",
              "mass_half": "Mitad\nde peso", "mass_double": "Doble\nde peso"}
    cubes = ("nominal", "mass_half", "mass_double", "side_4.5", "side_5.5", "side_4.0", "side_6.0")
    fig = Figure(figsize=(13, 4.8), layout="constrained")
    styles = (("continue", "Sin maniobra", "#cbd5e1"), ("dv", "Δv y ángulo exacto", "#64748b"),
              ("touch", "Tacto y ángulo exacto", "#99d5cc"), ("sightless", "Tacto y ángulo estimado", "#0f766e"))
    axes, x = fig.subplots(1, 2), np.arange(len(cubes))
    for ax, metric, title in zip(axes, ("falls", "goals"), ("Caídas (%)", "Giros exitosos (%)")):
        for i, (arm, name, color) in enumerate(styles):
            ax.bar(x + (i - 1.5) * .2, [100 * summary["cubes"][cube][arm][metric] / summary["cubes"][cube][arm]["trials"] for cube in cubes], .2, label=name, color=color)
        ax.set_ylabel(title)
        ax.set_xticks(x, [labels[cube] for cube in cubes], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper center")
    fig.savefig(output / "falls-and-goals.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("explore", "freeze", "run"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--alarm", type=Path, default=Path("results/multidirection-alarm-v1"))
    parser.add_argument("--model", type=Path, default=Path("results/estimated-yaw-v1"))
    parser.add_argument("--frozen", type=Path, default=Path("results/new-cubes-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/new-cubes-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    known = read_json(args.model / "protocol.json")["forces"]
    args.forces = {name: (tuple(known[name][0]), tuple(known[name][1])) for name in FORCES}
    args.cubes = tuple(CUBES) if args.phase == "explore" else CONFIRM_CUBES
    if args.phase == "explore":
        explore(args)
        return
    files = {"maneuver": args.maneuver, "alarm": args.alarm / "touch_alarm-multidirection.pt", "alarm_threshold": args.alarm / "offline.json",
             "estimator": args.model / "yaw-estimator.pt"}
    fixed = json.loads(json.dumps({"forces": args.forces, "cubes": {cube: {"side_cm": NOMINAL_SIDE_CM * CUBES[cube][0], "mass_g": NOMINAL_MASS_G * CUBES[cube][1]}
                                                                    for cube in args.cubes},
                                   "sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}}))
    if args.phase == "freeze":
        if (args.frozen / "protocol.json").exists():
            parser.error("The protocol is already frozen")
        write_json(args.frozen / "protocol.json", {
            "seeds": SEEDS, "frictions": FRICTIONS, "arms": {name: {"alarm": alarm, "yaw": yaw} for name, (alarm, yaw) in ARMS.items()}, **fixed,
            "groups": GROUPS, "retraining": "None. Networks, threshold and maneuver were fitted to the nominal cube only",
            "rules": {f"{group}: {name}": f"{metric}, sightless minus {ref}, {'upper bound below' if below else 'lower bound above'} {limit:+} points"
                      for group in TESTED for name, (metric, ref, limit, below) in RULES.items()},
            "descriptive": "Extreme sizes, single cubes, estimate error, and alarms before the force or in controls, already seen to grow in explore.json",
            "falls": "Within the trial or one second later", "interval_level": LEVEL, "stopping": "One run, no interim look"})
        print("frozen:", ", ".join(args.cubes))
        return
    frozen = read_json(args.frozen / "protocol.json")
    assert all(frozen[key] == value for key, value in fixed.items())
    seeds = list(args.seeds or frozen["seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = spread(args, block, seeds, 1)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(args.cubes) * len(args.forces) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds, args.cubes)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary)
    print(json.dumps(summary["confirmed"], indent=1))


if __name__ == "__main__":
    main()
