"""Plot the measured changes in yaw after the verified grasp-recovery ramp."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from run_closed_loop import TARGET_DEG, TARGET_TOLERANCE_DEG
from record_rollout import CONTACT_GROUPS, ENV_ID, SUPPORT_THRESHOLD_N
from run_pause_regrasp import ACTUATORS
from run_yaw_authority import ASSIST, BASELINE, WIDER


METHODS = (BASELINE, WIDER, ASSIST)
LABELS = {BASELINE: "Giro actual", WIDER: "Mayor recorrido del meñique", ASSIST: "Segundo dedo"}
COLORS = dict(zip(METHODS, ("#59636d", "#aa5c11", "#127963")))


def plot_summary(output, data):
    fig = Figure(figsize=(10.7, 4.2), layout="constrained")
    outcomes, angles = fig.subplots(1, 2)
    positions = np.arange(2)
    cohort = data["baseline_survived_with_positive_yaw_excess"]
    for index, name in enumerate(METHODS):
        report = data["outcomes"][name]["by_case"]["outward"]
        bars = outcomes.bar(positions + (index - 1) * .24, [report["joint"], report["drops"]],
                            width=.23, color=COLORS[name], label=LABELS[name])
        outcomes.bar_label(bars, padding=3)
    outcomes.set_xticks(positions, ["Recuperación y giro", "Caídas"])
    outcomes.set_ylabel("Ensayos con pulso hacia fuera")
    outcomes.yaxis.set_major_locator(MaxNLocator(integer=True))
    outcomes.set_ylim(0, outcomes.get_ylim()[1] * 1.25)
    outcomes.legend(frameon=False, loc="upper left")
    error = [cohort[name]["mean_final_error_deg"] for name in METHODS]
    bars = angles.bar(np.arange(3), error, color=[COLORS[name] for name in METHODS], width=.63)
    angles.bar_label(bars, labels=[f"{angle:.1f}°".replace(".", ",") for angle in error], padding=3)
    angles.set_xticks(np.arange(3), [LABELS[name] for name in METHODS], rotation=12, ha="right")
    angles.set_ylabel("Error angular final medio")
    angles.set_title(f"{cohort[BASELINE]['trials']} casos con exceso angular al completar la rampa", fontsize=10)
    angles.set_ylim(0, angles.get_ylim()[1] * 1.12)
    for axis in (outcomes, angles):
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Efecto de modificar el giro después de recuperar el agarre")
    fig.savefig(output / "yaw-authority-results.png", dpi=160)


def choose_example(output, summary):
    matches = []
    for coefficient in summary["by_coefficient"]:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(row["seed"], row["condition"], row["method"]): row for row in csv.DictReader(file)}
        for seed, case, name in table:
            if name != BASELINE or case != "outward":
                continue
            group = {name: table[seed, case, name] for name in METHODS}
            old, assist = group[BASELINE], group[ASSIST]
            if old["dropped"] != "False" or assist["dropped"] != "False" or not old["ramp_completion_frame"]:
                continue
            improvement = float(old["final_yaw_error_deg"]) - float(assist["final_yaw_error_deg"])
            rank = assist["recovery_and_goal"] == "True" and old["recovery_and_goal"] == "False", improvement
            matches.append((rank, (coefficient, folder, group)))
    return max(matches, key=lambda match: match[0])[1] if matches else None


def plot_example(output, example):
    coefficient, folder, group = example
    baseline = group[BASELINE]
    start, duration = int(baseline["pulse_start_action"]), int(baseline["pulse_duration_steps"])
    end_ramp = int(baseline["ramp_completion_frame"])
    fig = Figure(figsize=(10.6, 8.7), layout="constrained")
    angle, support, motor, assist = axes = fig.subplots(4, 1, sharex=True)
    for name, row in group.items():
        color, label = COLORS[name], LABELS[name]
        with np.load(folder / row["trace"]) as data:
            frame = np.arange(len(data["time_s"]))
            angle.plot(frame, data["yaw_deg"], color=color, lw=1.6, label=label)
            support.step(frame, data["supporting_fingers"], where="post", color=color, lw=1.5)
            motor.step(frame, data["turn_command"], where="post", color=color, lw=1.5)
            assist.step(frame, data["auxiliary_finger_command"], where="post", color=color, lw=1.5)
    angle.axhspan(TARGET_DEG - TARGET_TOLERANCE_DEG, TARGET_DEG + TARGET_TOLERANCE_DEG, color="#dcebe1", alpha=.8)
    angle.set_ylabel("Giro relativo (°)")
    angle.legend(frameon=False, loc="best", ncols=3)
    support.set_ylabel("Dedos en apoyo")
    support.yaxis.set_major_locator(MaxNLocator(integer=True))
    motor.axhline(-.45, color=".5", linestyle=":", linewidth=1)
    motor.set_ylabel("Comando del\nmeñique")
    assist.set_ylabel("Comando del\nsegundo dedo")
    assist.set_xlabel("Fotograma  ·  40 ms por paso")
    for axis in axes:
        axis.axvspan(start, start + duration, color="#ddc3ab", alpha=.35)
        axis.axvline(end_ramp, color=".45", linestyle="--", linewidth=1)
        axis.set_xlim(max(13, start - 8), frame[-1])
        axis.grid(axis="y", alpha=.17)
    mu = coefficient.replace(".", ",")
    fig.suptitle(f"Semilla {baseline['seed']} · pulso hacia fuera · fricción {mu}\n"
                 f"Pulso sombreado en beige · Rampa completa en el cuadro {end_ramp}")
    fig.savefig(output / "yaw-authority-by-frame.png", dpi=160)


def contact_diagnostic(output, summary, digit):
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    try:
        raw = env.unwrapped
        actuator = raw.model.actuator(ACTUATORS[digit]).id
        joint_id = raw.model.actuator_trnid[actuator, 0]
        joint_name = raw.model.joint(joint_id).name
        robot_joints = [name for name in raw._model_names.joint_names if name.startswith("robot")]
        observation_index = robot_joints.index(joint_name)
    finally:
        env.close()
    contact_index = tuple(CONTACT_GROUPS).index(digit)
    matches = []
    for coefficient in summary["by_coefficient"]:
        folder = output / f"mu-{coefficient}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            rows = {(row["seed"], row["method"]): row for row in csv.DictReader(file) if row["condition"] == "outward"}
        for (seed, method), row in rows.items():
            if method != BASELINE or row["dropped"] != "False" or row["goal_above_at_ramp_end"] != "True":
                continue
            wider = rows[seed, WIDER]
            with np.load(folder / row["trace"]) as a, np.load(folder / wider["trace"]) as b:
                frames = slice(int(row["ramp_completion_frame"]) + 1, len(a["executed_action"]))
                if frames.start >= frames.stop:
                    continue
                action = b["executed_action"][frames, actuator] - a["executed_action"][frames, actuator]
                joint = b["observation"][frames, observation_index] - a["observation"][frames, observation_index]
                support = a["contact_force_n"][frames, contact_index] >= SUPPORT_THRESHOLD_N
                wider_support = b["contact_force_n"][frames, contact_index] >= SUPPORT_THRESHOLD_N
                matches.append({"seed": int(seed), "coefficient": coefficient, "frames": len(action),
                                "a_support_frames": int(support.sum()), "b_support_frames": int(wider_support.sum()),
                                "a_min_command": float(a["executed_action"][frames, actuator].min()),
                                "b_min_command": float(b["executed_action"][frames, actuator].min()),
                                "max_delta_joint_deg": float(np.degrees(np.max(np.abs(joint))))})
    report = {"digit": digit, "joint": joint_name, "paired_episodes": len(matches), "pairs": matches}
    if matches:
        frames = sum(row["frames"] for row in matches)
        report.update(
            compared_frames=frames, baseline_support_frames=sum(row["a_support_frames"] for row in matches),
            wider_support_frames=sum(row["b_support_frames"] for row in matches),
            baseline_trials_without_support=sum(row["a_support_frames"] == 0 for row in matches),
            median_max_paired_joint_change_deg=float(np.median([row["max_delta_joint_deg"] for row in matches])),
        )
    (output / "drive-contact-diagnosis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    plot_summary(args.run, summary["overall"])
    contact_diagnostic(args.run, summary, protocol["drive"]["digit"])
    example = choose_example(args.run, summary)
    if example is not None:
        plot_example(args.run, example)
        coefficient, _, rows = example
        (args.run / "example.json").write_text(json.dumps({"coefficient": coefficient, "rows": rows}, indent=2) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    main()
