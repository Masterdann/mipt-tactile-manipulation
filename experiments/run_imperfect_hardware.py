"""Test the frozen alarm, yaw estimator and maneuver with imperfect sensors, motors and friction, without retraining.

explore: every fault at several sizes on used seeds, to choose the conditions of the test.
freeze:  write the protocol, rules and hashes before opening the new seeds.
run:     simulate the frozen protocol once. --seeds repeats it on used seeds, for checks only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import ACTUATORS, FRICTIONS, STEPS, read_json, write_json, write_rows
from run_new_cubes import CUBES, set_cube
from run_touch_alarm_confirmation import NewTouchController
from run_touch_generalization import Bootstrap
from run_varied_maneuver_confirmation import CONFIRM_FORCES, RESERVED_PUSH
from search_recovery_ceiling import EXTRA
from train_multidirection_alarm import RESERVED
from train_touch_alarm import TOUCH_CHANNELS, add_noise
from train_yaw_estimator import Bench, DegradedYaw, YawController, random_state, spread, trial_noise


SEEDS = tuple(range(31000, 31256))
EXPLORE_SEEDS = tuple(range(21500, 21530))   # Already opened.
TEST_CUBES = ("nominal", "side_4.5", "side_5.5", "mass_half", "mass_double")
FORCES = CONFIRM_FORCES
# Sensors: delay in 40 ms frames, share of silent channels, one silent finger, gain error (sd), drift at the end of the trial (sd, N),
# joint offset (sd, rad). Motors: delay in frames, strength error (uniform, +-), command offset (sd, share of half the range).
# Friction: factor on the three known coefficients.
FAULTS = {
    "clean": {},
    "sensor_delay_40ms": {"sensor_delay": 1}, "sensor_delay_80ms": {"sensor_delay": 2}, "sensor_delay_120ms": {"sensor_delay": 3},
    "silent_10pct": {"silent": .1}, "silent_25pct": {"silent": .25}, "silent_finger": {"finger": True},
    "gain_20pct": {"gain": .2}, "gain_40pct": {"gain": .4}, "drift_0.05N": {"drift": .05}, "drift_0.2N": {"drift": .2},
    "joint_offset_3deg": {"joints": .05},
    "motor_delay_40ms": {"motor_delay": 1}, "motor_delay_80ms": {"motor_delay": 2},
    "strength_15pct": {"strength": .15}, "strength_30pct": {"strength": .3}, "command_offset_5pct": {"offset": .05},
    "friction_x0.7": {"friction": .7}, "friction_x1.4": {"friction": 1.4},
    "everything_mild": {"sensor_delay": 1, "silent": .1, "gain": .2, "drift": .05, "joints": .03, "motor_delay": 1, "strength": .15, "offset": .03},
}
MOTOR_KEYS = {"motor_delay", "strength", "offset", "friction"}
# arm: (alarm, yaw)
ARMS = {"continue": (None, "exact"), "dv": ("dv", "exact"), "touch": ("touch", "estimate")}


TESTED = ("sensor_delay_40ms", "sensor_delay_80ms", "silent_10pct", "silent_finger", "motor_delay_40ms", "strength_30pct", "friction_x0.7",
          "everything_mild")
# rule: (metric, reference arm, reference condition (None: the same one), limit in points, whether the difference must stay below it), for touch
RULES = {"fewer_falls_than_continue": ("fell", "continue", None, 0., True), "falls_close_to_clean": ("fell", "touch", "clean", 2., True),
         "turns_close_to_clean": ("goal_reached", "touch", "clean", -5., False)}
ALARM_RULE = "clean: falls_as_good_as_dv"   # Both alarms with the same maneuver. Limit of 1 point.
LEVEL = 1 - .05 / (len(TESTED) * len(RULES) + 1)


def arms_of(fault):
    """Sensor faults cannot change the arms that never read the sensors, so those arms run once, without faults."""
    return tuple(ARMS) if not fault or MOTOR_KEYS & fault.keys() else ("touch",)


class Faults:
    """Fixed faults of one trial setup: the same for every arm and force of a seed and friction."""

    def __init__(self, fault, seed, friction, channels):
        rng, get = random_state(seed, round(100 * friction), 73), fault.get
        # Always draw everything, so that a combined condition reuses the faults of the single ones.
        order, finger = rng.permutation(TOUCH_CHANNELS), int(rng.integers(len(channels)))
        gain, drift, joints = rng.standard_normal(TOUCH_CHANNELS), rng.standard_normal(TOUCH_CHANNELS), rng.standard_normal(24)
        strength, offset = rng.uniform(-1, 1, 20), rng.standard_normal(20)
        self.sensor_delay, self.motor_delay = get("sensor_delay", 0), get("motor_delay", 0)
        self.gain = np.maximum(1 + get("gain", 0.) * gain, 0)
        self.gain[order[:round(get("silent", 0.) * TOUCH_CHANNELS)]] = 0
        self.silent = self.gain == 0
        if get("finger"):
            self.silent[channels[finger]] = True
        self.gain[self.silent] = 0
        self.drift, self.joints = np.where(self.silent, 0, get("drift", 0.) * drift), get("joints", 0.) * joints
        self.strength, self.offset = 1 + get("strength", 0.) * strength, get("offset", 0.) * offset

    def touch(self, tactile, frame):
        reading = np.asarray(tactile) * self.gain + self.drift * frame / (STEPS + EXTRA)
        return np.maximum(reading, 0).astype(np.float32)


class ImperfectController(YawController):
    """The deployed controller reading faulty sensors and driving faulty motors. The dv alarm keeps the exact cube pose."""

    def __init__(self, raw, *args, faults, dv, **kwargs):
        super().__init__(raw, *args, **kwargs)
        self.raw, self.faults, self.dv = raw, faults, dv
        self.touch_log, self.joint_log, self.commands = [], [], []
        # Every reset uses the normal motors, so all conditions start from the same state.
        self.set_strength(np.ones(20))

    def set_strength(self, scale):
        model = self.raw.model
        if not hasattr(self.raw, "normal_gain"):
            self.raw.normal_gain = model.actuator_gainprm[:, 0].copy()
        model.actuator_gainprm[:, 0] = self.raw.normal_gain * scale
        model.actuator_biasprm[:, 1] = -self.raw.normal_gain * scale

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        frame = len(self.modes)
        self.touch_log.append(self.faults.touch(tactile, frame))
        self.joint_log.append(self.data.qpos[self.joint_adr] + self.faults.joints)
        late = max(frame - self.faults.sensor_delay, 0)
        score, alarm = NewTouchController.alarm_decision(self, gate, speed, self.touch_log[late], peaks, yaw, position)
        noise = self.touch_noise[:, frame]
        reading = np.where(self.faults.silent, 0, add_noise(self.touch_log[late], noise)) if self.faults.silent.any() else add_noise(self.touch_log[late], noise)
        joints = self.joint_log[late] + self.joint_noise[frame]
        self.inputs.append(np.concatenate((reading, joints, self.last_action)).astype(np.float32))
        self.estimates.append(self.source(frame, yaw, self.inputs[-1]))
        if self.dv:
            alarm = bool(gate and self.velocity_changes[-1] >= self.threshold)
        return score, alarm and self.maneuver

    def __call__(self, tactile, action):
        if not self.commands:
            self.set_strength(self.faults.strength)
        self.commands.append(super().__call__(tactile, action))
        late = len(self.commands) - 1 - self.faults.motor_delay
        sent = self.commands[late] if late >= 0 else np.zeros_like(action)
        return np.clip(sent + self.faults.offset, -1, 1).astype(action.dtype)


def block(args, job):
    friction, seeds = job
    benches, rows = {}, []
    for scale in {fault.get("friction", 1.) for fault in args.faults.values()}:
        benches[scale] = Bench(args, friction * scale, [args.model])
    channels = [benches[1.].groups[digit] for digit in ACTUATORS]
    for seed in seeds:
        cube = TEST_CUBES[(seed + FRICTIONS.index(friction)) % len(TEST_CUBES)]
        for bench in benches.values():
            set_cube(bench.env.unwrapped, *CUBES[cube])
        for condition, fault in args.faults.items():
            bench, faults = benches[fault.get("friction", 1.)], Faults(fault, seed, friction, channels)
            for i, (name, force) in enumerate(args.forces.items()):
                for arm in arms_of(fault):
                    alarm, yaw = ARMS[arm]
                    source = bench.estimators[0].restart() if yaw == "estimate" else DegradedYaw()

                    def controller(*own, **settings):
                        return ImperfectController(*own, faults=faults, dv=alarm == "dv", **settings)

                    row = bench.run(seed, force, source, trial_noise(seed, friction, 800 + i), alarm is not None, controller)[0]
                    rows.append({"condition": condition, "cube": cube, "force": name, "arm": arm, **row, "friction": friction,
                                 "alarmed": row["alarm_frame"] is not None})
    return rows


def count(rows):
    pushed, quiet = ([row for row in rows if (row["force"] == "control") == own] for own in (False, True))
    delays = [row["alarm_frame"] - row["force_start"] for row in pushed if row["alarmed"]]
    held = [abs(row["final_estimate_error_deg"]) for row in rows if not row["fell"]]
    return {"trials": len(pushed), "falls": sum(row["fell"] for row in pushed), "goals": sum(row["goal_reached"] for row in pushed),
            "controls": len(quiet), "control_falls": sum(row["fell"] for row in quiet), "false_alarms": sum(row["alarmed"] for row in quiet),
            "early_alarms": sum(delay <= 0 for delay in delays), "silent_falls": sum(row["fell"] and not row["alarmed"] for row in pushed),
            "median_delay": float(np.median(delays)) if delays else None, "final_estimate_error_deg": float(np.mean(held)) if held else None}


def tabulate(rows, faults):
    return {name: {arm: count([row for row in rows if row["condition"] == name and row["arm"] == arm]) for arm in arms_of(fault)}
            for name, fault in faults.items()}


def show(table):
    for name, arms in table.items():
        for arm, own in arms.items():
            print(f"{name:20} {arm:9}", {key: round(value, 1) if isinstance(value, float) else value for key, value in own.items() if key != "trials"})


def explore(args):
    rows = spread(args, block, EXPLORE_SEEDS, 1)
    table = tabulate(rows, args.faults)
    args.frozen.mkdir(parents=True, exist_ok=True)
    write_json(args.frozen / "explore.json", {"seeds": EXPLORE_SEEDS, "faults": args.faults, "conditions": table})
    show(table)


def summarize(rows, seeds, faults):
    bootstrap = Bootstrap(seeds)
    table = {(row["seed"], row["friction"], row["force"], row["condition"], row["arm"]): row for row in rows}
    pushes = sorted({key[:3] for key in table if key[2] != "control"})

    def compare(metric, condition, arm, ref_condition, ref_arm, level=.95):
        if ref_arm not in arms_of(faults[ref_condition]):
            ref_condition = "clean"   # Arms that never read the sensors ran once.
        return bootstrap([key[0] for key in pushes],
                         [float(table[(*key, condition, arm)][metric]) - float(table[(*key, ref_condition, ref_arm)][metric]) for key in pushes], level)

    tests, confirmed = {}, {}
    for condition in TESTED:
        for name, (metric, ref, where, limit, below) in RULES.items():
            result = compare(metric, condition, "touch", where or condition, ref, LEVEL)
            tests[f"{condition}: {name}"] = {**result, "limit_pp": limit}
            confirmed[f"{condition}: {name}"] = result["interval_pp"][1] < limit if below else result["interval_pp"][0] > limit
    tests[ALARM_RULE] = {**compare("fell", "clean", "touch", "clean", "dv", LEVEL), "limit_pp": 1.}
    confirmed[ALARM_RULE] = tests[ALARM_RULE]["interval_pp"][1] < 1
    return {"confirmed": confirmed, "tests": tests, "conditions": tabulate(rows, faults),
            "touch_minus_dv": {name: {metric: compare(metric, name, "touch", name, "dv") for metric in ("fell", "goal_reached")} for name in faults},
            "dv_minus_clean_dv": {name: {metric: compare(metric, name, "dv", "clean", "dv") for metric in ("fell", "goal_reached")}
                                  for name, fault in faults.items() if "dv" in arms_of(fault)},
            "touch_by_force": {name: {force: count([row for row in rows if (row["condition"], row["arm"], row["force"]) == (name, "touch", force)])["falls"]
                                      for force in FORCES} for name in faults}}


def frozen_files(args):
    return {"maneuver": args.maneuver, "alarm": args.alarm / "touch_alarm-multidirection.pt", "alarm_threshold": args.alarm / "offline.json",
            "estimator": args.model}


def freeze(args):
    protocol = {
        "seeds": SEEDS, "frictions": FRICTIONS, "forces": args.forces, "cubes": TEST_CUBES,
        "cube_of_a_trial": "One of the five per seed and friction, the same in every condition and arm", "conditions": args.faults,
        "arms": {name: arms_of(fault) for name, fault in args.faults.items()},
        "rules": {**{f"{condition}: {name}": f"{metric}, touch minus {ref} in {where or 'the same condition'}, {'upper bound below' if below else 'lower bound above'} {limit:+} points"
                     for condition in TESTED for name, (metric, ref, where, limit, below) in RULES.items()},
                  ALARM_RULE: "fell, touch minus dv with the same maneuver, upper bound below +1 point"},
        "interval_level": LEVEL, "falls": "Within the trial or one second later", "stopping": "One run, no interim look",
        "sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in frozen_files(args).items()}}
    with (args.frozen / "protocol.json").open("x") as file:
        json.dump(protocol, file, indent=2)
    print(json.dumps(protocol["rules"], indent=1), LEVEL)


def plot(output, summary):
    labels = {"clean": "Sin fallos", "sensor_delay_40ms": "Sensores\n40 ms tarde", "sensor_delay_80ms": "Sensores\n80 ms tarde", "silent_10pct": "10 % de\ncanales mudos",
              "silent_finger": "Un dedo\nsin tacto", "motor_delay_40ms": "Motores\n40 ms tarde", "strength_30pct": "Fuerza\n±30 %", "friction_x0.7": "Fricción\n30 % menor",
              "everything_mild": "Todo junto,\nsuave"}
    styles = (("continue", "Sin maniobra", "#cbd5e1"), ("dv", "Δv y ángulo exacto", "#64748b"), ("touch", "Solo tacto y articulaciones", "#0f766e"))
    fig = Figure(figsize=(12, 7.5), layout="constrained")
    axes, x = fig.subplots(2, 1, sharex=True), np.arange(len(labels))
    for ax, (metric, title) in zip(axes, (("falls", "Caídas (%)"), ("goals", "Giros exitosos (%)"))):
        for i, (arm, name, color) in enumerate(styles):
            own = [summary["conditions"][condition].get(arm, summary["conditions"]["clean"][arm]) for condition in labels]
            ax.bar(x + (i - 1) * .27, [100 * item[metric] / item["trials"] for item in own], .27, label=name, color=color)
        ax.set_ylabel(title)
        ax.set_xticks(x, labels.values(), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3, loc="outside upper center")
    fig.savefig(output / "falls-and-goals.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("explore", "freeze", "run"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/varied-maneuver-v1/maneuver.json"))
    parser.add_argument("--alarm", type=Path, default=Path("results/varied-cubes-v1"))
    parser.add_argument("--model", type=Path, default=Path("results/varied-cubes-v1/yaw-estimator.pt"))
    parser.add_argument("--frozen", type=Path, default=Path("results/imperfect-hardware-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/imperfect-hardware-v1"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", help="Already used seeds, for checks only")
    args = parser.parse_args()
    known = read_json(Path("results/estimated-yaw-v1/protocol.json"))["forces"]
    known[RESERVED_PUSH] = (RESERVED["-x+y"], known["y+_same"][1])
    args.forces, args.faults = {name: (tuple(known[name][0]), tuple(known[name][1])) for name in FORCES}, FAULTS
    if args.phase == "explore":
        explore(args)
        return
    args.faults = {name: FAULTS[name] for name in ("clean", *TESTED)}
    if args.phase == "freeze":
        freeze(args)
        return
    frozen = read_json(args.frozen / "protocol.json")
    for name, path in frozen_files(args).items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen["sha256"][name], f"{name} changed after freezing"
    assert frozen["conditions"] == json.loads(json.dumps(args.faults))
    seeds = list(args.seeds or frozen["seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = spread(args, block, seeds, 1)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(FORCES) * sum(len(arms_of(fault)) for fault in args.faults.values())
    write_rows(args.output / "episodes.csv", rows)
    summary = summarize(rows, seeds, args.faults)
    write_json(args.output / "summary.json", summary)
    plot(args.output, summary)
    show(summary["conditions"])
    for name, own in summary["tests"].items():
        print(summary["confirmed"][name], name, own)


if __name__ == "__main__":
    main()
