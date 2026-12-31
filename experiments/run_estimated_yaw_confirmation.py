"""Confirm the controller that never reads the cube pose: touch alarm plus the yaw estimated from touch, joints and commands.

freeze: write the protocol, rules and hashes before opening the new seeds.
run:    simulate the frozen protocol once. --seeds repeats it on used seeds, for checks only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import FRICTIONS, read_json, write_json, write_rows
from run_multidirection_confirmation import all_forces
from run_touch_generalization import KNOWN, Bootstrap
from train_multidirection_alarm import RESERVED_CONE_DEG
from train_touch_alarm import NOISE_GAIN, NOISE_N, ONSETS
from train_yaw_estimator import JOINT_NOISE_RAD, JOINT_OFFSET_RAD, Bench, DegradedYaw, spread, trial_noise


SEEDS = tuple(range(25000, 25384))
# arm: (source of the yaw, whether the touch alarm starts the maneuver)
ARMS = {"continue": ("exact", False), "exact": ("exact", True), "estimate": ("estimate", True), "average": ("average", True)}
MARGIN_PP, GOAL_MARGIN_PP, LEVEL = 1., 5., 1 - .05 / 6
# name: (group of forces, metric, reference arm, limit in points, whether the difference must stay below it)
RULES = {
    "known_falls_as_good_as_exact": ("known", "fell", "exact", MARGIN_PP, True),
    "varied_falls_as_good_as_exact": ("varied", "fell", "exact", MARGIN_PP, True),
    "known_turns_close_to_exact": ("known", "goal_reached", "exact", -GOAL_MARGIN_PP, False),
    "varied_turns_close_to_exact": ("varied", "goal_reached", "exact", -GOAL_MARGIN_PP, False),
    "varied_falls_better_than_continue": ("varied", "fell", "continue", 0., True),
    "sensors_inform_the_turn": ("varied", "goal_reached", "average", 0., False)}


class AverageYaw:
    """The mean yaw of the training trials at each frame. It uses no sensor."""

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def __call__(self, frame, *_):
        return float(self.trajectory[min(frame, len(self.trajectory) - 1)])


def block(args, job):
    friction, seeds = job
    bench, rows = Bench(args, friction, [args.model / "yaw-estimator.pt"]), []
    average = AverageYaw(read_json(args.model / "average-yaw.json")["yaw_deg"])
    for seed in seeds:
        for i, (name, force) in enumerate(args.forces.items()):
            noise = trial_noise(seed, friction, 700 + i)
            for arm, (source, maneuver) in ARMS.items():
                reader = {"exact": DegradedYaw, "estimate": bench.estimators[0].restart, "average": lambda: average}[source]()
                row = bench.run(seed, force, reader, noise, maneuver)[0]
                rows.append({"force": name, "arm": arm, **row})
    return rows


def groups_of(forces, frozen):
    varied = [*frozen["earlier_unseen"], *frozen["reserved"]]
    return {"known": ["ramp", "ramp20"], "varied": varied, "reserved": frozen["reserved"], "harmless": frozen["harmless"], "control": ["control"],
            **{name: [name] for name in forces}}


def summarize(rows, seeds, groups):
    bootstrap = Bootstrap(seeds)
    table = {(row["seed"], row["friction"], row["force"], row["arm"]): row for row in rows}
    keys = {name: sorted({key[:3] for key in table if key[2] in forces}) for name, forces in groups.items()}

    def compare(group, metric, test, ref, level=.95):
        return bootstrap([key[0] for key in keys[group]],
                         [float(table[(*key, test)][metric]) - float(table[(*key, ref)][metric]) for key in keys[group]], level)

    def count(group, arm):
        own = [table[(*key, arm)] for key in keys[group]]
        held = [row for row in own if not row["fell"]]
        return {"trials": len(own), "falls": sum(row["fell"] for row in own), "goals": sum(row["goal_reached"] for row in own),
                "alarms": sum(row["alarm_frame"] is not None for row in own),
                "mean_estimate_error_deg": float(np.mean([row["estimate_error_deg"] for row in held])) if held else None,
                "final_estimate_error_deg": float(np.mean([abs(row["final_estimate_error_deg"]) for row in held])) if held else None,
                "final_estimate_bias_deg": float(np.mean([row["final_estimate_error_deg"] for row in held])) if held else None}

    tests, confirmed = {}, {}
    for name, (group, metric, ref, limit, below) in RULES.items():
        tests[name] = {**compare(group, metric, "estimate", ref, LEVEL), "limit_pp": limit}
        low, high = tests[name]["interval_pp"]
        confirmed[name] = high < limit if below else low > limit
    return {"confirmed": confirmed, "tests": tests, "arms": {name: {arm: count(name, arm) for arm in ARMS} for name in groups},
            "estimate_minus": {name: {ref: {metric: compare(name, metric, "estimate", ref) for metric in ("fell", "goal_reached")}
                                      for ref in ARMS if ref != "estimate"} for name in groups}}


def plot(output, summary, frozen):
    forces = ["ramp", "ramp20", *frozen["earlier_unseen"], *frozen["reserved"], *frozen["harmless"]]
    fig = Figure(figsize=(17, 8), layout="constrained")
    axes, x = fig.subplots(2, 1, sharex=True), np.arange(len(forces))
    styles = (("continue", "Sin maniobra", "#cbd5e1"), ("average", "Ángulo medio, sin sensores", "#f0b37e"),
              ("exact", "Ángulo exacto", "#64748b"), ("estimate", "Ángulo estimado", "#0f766e"))
    for ax, metric, label in zip(axes, ("falls", "goals"), ("Caídas (%)", "Giros exitosos (%)")):
        for i, (arm, name, color) in enumerate(styles):
            ax.bar(x + (i - 1.5) * .21, [100 * summary["arms"][force][arm][metric] / summary["arms"][force][arm]["trials"] for force in forces], .21, label=name, color=color)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xticks(x, forces, rotation=35, ha="right", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper center")
    fig.savefig(output / "falls-and-goals.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--alarm", type=Path, default=Path("results/multidirection-alarm-v1"))
    parser.add_argument("--model", type=Path, default=Path("results/estimated-yaw-v1"), help="Holds the estimator and the protocol")
    parser.add_argument("--output", type=Path, default=Path("runs/estimated-yaw-confirmation-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    previous = read_json(args.alarm / "protocol.json")
    args.forces = {name: (tuple(direction), tuple(profile)) for name, (direction, profile) in previous["forces"].items()}
    assert set(KNOWN) <= set(args.forces) <= set(all_forces())
    files = {"maneuver": args.maneuver, "alarm": args.alarm / "touch_alarm-multidirection.pt", "alarm_threshold": args.alarm / "offline.json",
             "estimator": args.model / "yaw-estimator.pt", "average_yaw": args.model / "average-yaw.json"}
    fixed = json.loads(json.dumps({"forces": args.forces, "sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}}))
    if args.phase == "freeze":
        if (args.model / "protocol.json").exists():
            parser.error("The protocol is already frozen")
        write_json(args.model / "protocol.json", {
            "seeds": SEEDS, "frictions": FRICTIONS, "force_onset_frames": [ONSETS[0], ONSETS[1] - 1],
            "arms": {name: {"yaw": source, "maneuver": maneuver} for name, (source, maneuver) in ARMS.items()}, **fixed,
            **{name: previous[name] for name in ("earlier_unseen", "reserved", "harmless")},
            "estimator_inputs": "Noisy touch, noisy joint angles and past commands. The yaw is measured from the pose at frame 15",
            "reserved_from_training": f"Directions within {RESERVED_CONE_DEG} degrees of the reserved ones, and the abrupt and wave shapes",
            "noise": {"touch_n": NOISE_N, "touch_gain": NOISE_GAIN, "joint_rad": JOINT_NOISE_RAD, "joint_offset_rad": JOINT_OFFSET_RAD},
            "falls": "Within the trial or one second later",
            "rules": {name: f"{group}: {metric}, estimate minus {ref}, {'upper bound below' if below else 'lower bound above'} {limit:+} points"
                      for name, (group, metric, ref, limit, below) in RULES.items()},
            "interval_level": LEVEL, "stopping": "One run, no interim look"})
        print("frozen:", len(args.forces), "forces,", len(ARMS), "arms")
        return
    frozen = read_json(args.model / "protocol.json")
    assert all(frozen[key] == value for key, value in fixed.items())
    seeds = list(args.seeds or frozen["seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = spread(args, block, seeds, 2)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(args.forces) * len(ARMS)
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds, groups_of(args.forces, frozen))
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary, frozen)
    print(json.dumps({key: summary[key] for key in ("confirmed", "tests")}, indent=1))


if __name__ == "__main__":
    main()
