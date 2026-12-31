"""Probe timing and strength using the recorded loss onset of a paired baseline."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from record_rollout import ENV_ID, REPLAY_ATOL, assert_replay, collect
from run_closed_loop import FRAME_COLUMNS, RECOVERY_STEPS, STEPS, write_trial
from run_pilot import finger_maneuver
from run_reactive import CORRECTION_STEPS, THUMB_ACTUATOR


LEAD_FRAMES = (1, 3, 5)
GAINS = (0.125, 0.25, 0.4)


class ScheduledCorrection:
    def __init__(self, actuator, first_frame, gain):
        self.actuator, self.first_frame, self.gain = actuator, first_frame, gain
        self.scores, self.gates, self.alarms = [], [], []

    def __call__(self, tactile, action):
        frame = len(self.scores)
        self.scores.append(np.nan)
        self.gates.append(False)
        self.alarms.append(frame == self.first_frame)
        if self.first_frame <= frame < self.first_frame + CORRECTION_STEPS:
            action[self.actuator] = np.clip(action[self.actuator] + self.gain, -1.0, 1.0)
        return action


def summarize(output, rows):
    grouped = []
    for lead in LEAD_FRAMES:
        for gain in GAINS:
            group = [row for row in rows if row["lead_frames"] == lead and row["gain"] == gain]
            grouped.append({
                "lead_frames": lead, "gain": gain, "episodes": len(group),
                "recovered": sum(row["recovered_by_deadline"] for row in group),
                "new_recoveries": sum(row["recovered_by_deadline"] and not row["baseline_recovered"] for row in group),
                "lost_recoveries": sum(row["baseline_recovered"] and not row["recovered_by_deadline"] for row in group),
                "goal_successes": sum(row["goal_reached"] for row in group),
                "mean_yaw_error_delta_deg": float(np.mean([row["delta_error_deg"] for row in group])),
                "started_before_first_pulse_response": sum(row["corrected_before_or_at_pulse"] for row in group),
            })
    baseline = {row["seed"]: row for row in rows}
    possible = {row["seed"] for row in rows if row["recovered_by_deadline"] and not row["baseline_recovered"]}
    report = {
        "baseline_episodes": len(baseline), "baseline_recovered": sum(row["baseline_recovered"] for row in baseline.values()),
        "baseline_goal_successes": sum(row["baseline_goal_reached"] for row in baseline.values()),
        "new_recoveries_in_any_tested_combination": len(possible), "grid": grouped,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    delta = np.array([row["new_recoveries"] - row["lost_recoveries"] for row in grouped])
    grid = delta.reshape(len(LEAD_FRAMES), len(GAINS))
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    extent = max(1, np.max(np.abs(grid)))
    ax.imshow(grid, cmap="RdBu", vmin=-extent, vmax=extent)
    for (row, column), value in np.ndenumerate(grid):
        ax.text(column, row, f"{value:+d}", ha="center", va="center", color="white" if abs(value) > extent / 2 else "#17243a")
    ax.set(title="Cambio en recuperaciones respecto al control", xlabel="Incremento del comando del pulgar",
           ylabel="Adelanto programado (ms)", xticks=range(len(GAINS)), xticklabels=list(GAINS),
           yticks=range(len(LEAD_FRAMES)), yticklabels=[40 * lead for lead in LEAD_FRAMES])
    fig.savefig(output / "timing-gain.png", dpi=140)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, default=Path("runs/closed-loop-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/correction-diagnostic-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    with (args.paired / "episodes.csv").open(encoding="utf-8", newline="") as file:
        cases = [row for row in csv.DictReader(file) if row["method"] == "baseline" and row["condition"] == "pulse"
                 and row["lost_by_deadline"] == "True"]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "traces").mkdir()
    (args.output / "protocol.json").write_text(json.dumps({
        "paired_source": str(args.paired.resolve()), "lead_frames": LEAD_FRAMES, "gains": GAINS,
        "duration_steps": CORRECTION_STEPS, "seeds": [int(case["seed"]) for case in cases],
        "timing_source": "First sustained loss onset measured in the baseline after the scheduled pulse starts.",
    }, indent=2) + "\n", encoding="utf-8")

    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    rows = []
    try:
        model = env.unwrapped.model
        actuator = model.actuator(THUMB_ACTUATOR).id
        nominal = finger_maneuver(model, np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype))
        with gzip.open(args.output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FRAME_COLUMNS)
            writer.writeheader()
            for case in cases:
                seed, start, pulse = int(case["seed"]), int(case["pulse_start_action"]), float(case["pulse_x_n"])
                with np.load(args.paired / case["trace"]) as data:
                    onsets = np.flatnonzero(data["support_loss_onset"])
                    first = int(onsets[onsets > start][0])
                    states, forces = data["observation"], data["contact_force_n"]
                if first > start + RECOVERY_STEPS:
                    raise RuntimeError("The baseline loss falls beyond the recovery deadline")
                for lead in LEAD_FRAMES:
                    for gain in GAINS:
                        frame = first - lead
                        trigger = ScheduledCorrection(actuator, frame, gain)
                        run = collect(env, seed, nominal, pulse_force_n=pulse, pulse_start_step=start,
                                      policy=trigger, measure_motion=True)
                        np.testing.assert_allclose(run.states[:frame + 1], states[:frame + 1], atol=REPLAY_ATOL, rtol=0)
                        np.testing.assert_allclose(run.contact_forces[:frame + 1], forces[:frame + 1], atol=REPLAY_ATOL, rtol=0)
                        if not rows:
                            replay = collect(env, seed, nominal, pulse_force_n=pulse, pulse_start_step=start,
                                             policy=ScheduledCorrection(actuator, frame, gain), measure_motion=True)
                            assert_replay(run, replay)
                        row = write_trial(args.output, writer, seed, "pulse", f"lead{lead}-gain{gain}", start, run, trigger, nominal)
                        row.update(lead_frames=lead, gain=gain, baseline_loss_frame=first,
                                   baseline_recovered=case["recovered_by_deadline"] == "True",
                                   baseline_goal_reached=case["goal_reached"] == "True",
                                   delta_error_deg=row["final_yaw_error_deg"] - float(case["final_yaw_error_deg"]))
                        rows.append(row)
    finally:
        env.close()
    report = summarize(args.output, rows)
    print(f"Completed {len(rows)} interventions across {report['baseline_episodes']} paired losses.")


if __name__ == "__main__":
    main()
