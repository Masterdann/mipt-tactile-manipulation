"""Replay a diagnostic sample and attribute loaded fingers to contact counterparts."""

import argparse
import csv
import gzip
import json
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import ENV_ID, SUPPORT_THRESHOLD_N
from run_contact_yaw import ADAPTIVE, ContactYawController
from run_pause_regrasp import ACTUATORS, STEPS, Drive, Pulse, run_episode
from tune_turning_a import evaluation_start, write_json


COUNTERPARTS = ("cube", "hand", "world", "other")
MAX_SAMPLE_PER_COEFFICIENT = 8


class CounterpartObserver(ContactYawController):
    def __init__(self, raw, *args, **kwargs):
        super().__init__(raw, *args, **kwargs)
        self.model = raw.model
        self.body_names = [self.model.body(i).name for i in range(self.model.nbody)]
        self.forces_by_frame = {}

    def __call__(self, tactile, action):
        action = super().__call__(tactile, action)
        digit = self.selected_trace[-1]
        if digit:
            loads = dict.fromkeys(COUNTERPARTS, 0.)
            wrench = np.empty(6)
            for index, contact in enumerate(self.data.contact):
                if contact.efc_address < 0:
                    continue
                a, b = [self.body_names[body] for body in self.model.geom_bodyid[contact.geom]]
                prefix = "robot0:" + digit
                if a.startswith(prefix):
                    other = b
                elif b.startswith(prefix):
                    other = a
                else:
                    continue
                if other == "object":
                    counterpart = "cube"
                elif other.startswith("robot0:"):
                    counterpart = "hand"
                else:
                    counterpart = "world" if other == "world" else "other"
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                loads[counterpart] += float(wrench[0])
            self.forces_by_frame[len(self.modes) - 1] = loads
        return action


def diagnose(run_path, protocol, frozen):
    drive = Drive(**protocol["drive"])
    pulse = Pulse(**protocol["pulse_config"]["outward"])
    trials, measurements = [], []
    for coefficient in protocol["coefficients"]:
        folder = run_path / f"mu-{coefficient:.2f}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            sample = [
                row for row in csv.DictReader(file) if row["method"] == ADAPTIVE and row["condition"] == "outward"
                and int(row["finger_assist_frames"]) - int(row["selected_real_support_frames"]) >= 10
            ][:MAX_SAMPLE_PER_COEFFICIENT]
        env = gym.make(ENV_ID)
        try:
            raw = env.unwrapped
            actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
            groups = sensor_groups(raw)
            reset_scene = matched_reset(raw.model, coefficient)
            hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
            controller = partial(CounterpartObserver, authority=ADAPTIVE, choices=frozen["choices"],
                                 threshold=protocol["detector_threshold_m_s"])
            for row in sample:
                seed = int(row["seed"])
                trials.append({"seed": seed, "coefficient": coefficient})
                run, agent, _ = run_episode(env, seed, hold, "regrasp", drive, groups, actuators,
                                            evaluation_start(seed), pulse, controller=controller, reset_scene=reset_scene)
                with np.load(folder / row["trace"]) as archived:
                    np.testing.assert_array_equal(run.states, archived["observation"])
                    np.testing.assert_array_equal(run.actions, archived["executed_action"])
                    np.testing.assert_array_equal(agent.selected_trace, archived["selected_finger"][:-1])
                    cube_forces = archived["selected_finger_contact_n"]
                    for frame, loads in agent.forces_by_frame.items():
                        np.testing.assert_allclose(loads["cube"], cube_forces[frame], atol=1e-10, rtol=0.)
                        measurements.append({
                            "seed": seed, "coefficient": coefficient, "frame": frame, "time_s": float(run.time[frame]),
                            "selected_finger": agent.selected_trace[frame],
                            "tactile_peak_n": float(archived["selected_finger_tactile_n"][frame]),
                            **{f"normal_force_to_{name}_n": load for name, load in loads.items()},
                        })
        finally:
            env.close()
    return trials, measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.run / "frozen-finger-routes.json").read_text(encoding="utf-8"))
    gym.register_envs(gymnasium_robotics)
    trials, measurements = diagnose(args.run, protocol, frozen)
    discordant = [row for row in measurements if row["normal_force_to_cube_n"] < SUPPORT_THRESHOLD_N]
    report = {
        "sample_rule": "first eight outward trials per coefficient with at least ten selected frames without cube support",
        "support_threshold_n": SUPPORT_THRESHOLD_N, "exact_replays": len(trials), "trials": trials,
        "measured_frames": len(measurements), "selected_without_cube_support": len(discordant),
        "other_load_among_discordant_frames": {
            name: sum(row[f"normal_force_to_{name}_n"] >= SUPPORT_THRESHOLD_N for row in discordant)
            for name in COUNTERPARTS[1:]
        },
    }
    write_json(args.run / "tactile-contact-counterparts.json", report)
    if measurements:
        with gzip.open(args.run / "tactile-contact-counterparts.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=measurements[0].keys())
            writer.writeheader()
            writer.writerows(measurements)


if __name__ == "__main__":
    main()
