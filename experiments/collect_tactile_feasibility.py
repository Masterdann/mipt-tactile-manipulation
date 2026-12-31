"""Collect nominal traces for a later tactile-feasibility analysis."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from record_rollout import TOUCH_CHANNELS, support_events
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FIXED_THRESHOLD, FRICTIONS, PROFILES, STEP_S, STEPS,
    Drive, Pulse, controller_from, evaluation_start, matched_reset, read_json,
    run_episode, sensor_groups, write_json,
)

SEEDS = tuple(range(7400, 7784))
SMOKE_SEEDS = (7398, 7399)
OBSERVATION_FIELDS = ("time", "states", "poses", "contact_forces")
MOTION_FIELDS = (
    "cube_in_palm_m", "cube_above_palm_m", "palm_quat", "cube_quat", "finger_tangential_speed_m_s",
)
DECISION_FIELDS = ("gates", "counts", "peaks_trace", "velocity_changes", "alarms")


def verify_prefix(control, experiment, pulse_frame):
    baseline, agent, _ = control
    altered, other, _ = experiment
    observations = slice(None, pulse_frame + 1)
    for name in OBSERVATION_FIELDS:
        np.testing.assert_array_equal(getattr(baseline, name)[observations], getattr(altered, name)[observations])
    for name in MOTION_FIELDS:
        np.testing.assert_array_equal(getattr(baseline.motion, name)[observations],
                                      getattr(altered.motion, name)[observations])
    for name in DECISION_FIELDS:
        np.testing.assert_array_equal(getattr(agent, name)[observations], getattr(other, name)[observations])
    np.testing.assert_array_equal(baseline.actions[:pulse_frame], altered.actions[:pulse_frame])


def collect_friction(prior, seeds, friction, *, profiles=PROFILES, include_pose=False):
    gym.register_envs(gymnasium_robotics)
    env = gym.make(ENV_ID)
    drive, controller = Drive(**prior["drive"]), controller_from(prior)
    episodes, initial = [], []
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, friction)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        for index, seed in enumerate(seeds, 1):
            start = evaluation_start(seed)
            nominal = None
            for case, profile in profiles.items():
                pulse = Pulse(DIRECTION, 0., len(profile))
                trial = run_episode(env, seed, hold, "feedback", drive, groups, actuators, start, pulse,
                                    controller=controller, reset_scene=reset, pulse_profile_n=profile)
                run, agent, _ = trial
                assert len(run.time) == STEPS + 1
                expected = np.zeros(STEPS)
                expected[start:start + len(profile)] = profile
                np.testing.assert_array_equal(run.applied_force, expected)
                np.testing.assert_array_equal(run.actions, agent.nominal)
                assert agent.pause_frame is None and agent.resume_frame is None
                assert not any(agent.closures) and not any(agent.auxiliary_trace)
                if case == "control":
                    nominal = trial
                    initial.append(run.states[0].copy())
                else:
                    verify_prefix(nominal, trial, start)
                count, loss = support_events(run.contact_forces)
                episode = {
                    "seed": seed, "friction": friction, "scenario": case, "pulse_start": start,
                    "tactile": run.states[:, -TOUCH_CHANNELS:].copy(), "physical_count": count,
                    "loss_onset": loss, "tactile_count": np.asarray(agent.counts),
                    "relative_speed": np.asarray(agent.speeds), "velocity_change": np.asarray(agent.velocity_changes),
                    "reactive_alarm": np.asarray(agent.alarms, dtype=bool),
                    "archived_gate": np.asarray(agent.gates, dtype=bool),
                }
                if include_pose:
                    episode.update(cube_in_palm_m=run.motion.cube_in_palm_m,
                                   palm_quat=run.motion.palm_quat, cube_quat=run.motion.cube_quat)
                episodes.append(episode)
            if index % 64 == 0 or index == len(seeds):
                print(f"μ={friction:.2f} · {index}/{len(seeds)} seeds", flush=True)
    finally:
        env.close()
    return {key: np.asarray([episode[key] for episode in episodes]) for key in episodes[0]}, np.asarray(initial)


def collect(output, source, seeds, workers, *, profiles=PROFILES, include_pose=False):
    if next(iter(profiles), None) != "control" or any(profiles["control"]):
        raise ValueError("The zero-force control must be the first profile.")
    prior = read_json(source / "protocol.json")
    job = partial(collect_friction, prior, seeds, profiles=profiles, include_pose=include_pose)
    if workers == 1:
        results = list(map(job, FRICTIONS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(job, FRICTIONS))
    initial = results[0][1]
    for _, states in results:
        np.testing.assert_array_equal(states, initial)
    data = {key: np.concatenate([block[key] for block, _ in results]) for key in results[0][0]}
    n = len(seeds) * len(FRICTIONS) * len(profiles)
    shapes = {"seed": (n,), "friction": (n,), "scenario": (n,), "pulse_start": (n,),
              "tactile": (n, STEPS + 1, TOUCH_CHANNELS), "physical_count": (n, STEPS + 1),
              "loss_onset": (n, STEPS + 1),
              **{key: (n, STEPS) for key in ("tactile_count", "relative_speed", "velocity_change",
                                             "reactive_alarm", "archived_gate")}}
    if include_pose:
        shapes.update(cube_in_palm_m=(n, STEPS + 1, 3), palm_quat=(n, STEPS + 1, 4), cube_quat=(n, STEPS + 1, 4))
    assert {key: value.shape for key, value in data.items()} == shapes
    assert all(data[key].dtype == bool for key in ("loss_onset", "reactive_alarm", "archived_gate"))
    np.savez_compressed(output / "nominal.npz", **data)
    write_json(output / "protocol.json", {
        "environment": ENV_ID, "source": str(source), "seeds": seeds, "frictions": FRICTIONS,
        "pulse_profiles_n": profiles, "pulse_direction_world": DIRECTION, "step_s": STEP_S,
        "pulse_start": "evaluation_start(seed); first force after observing that frame",
        "controller": "Frozen guarded DoseController in feedback mode, with no maneuver",
        "fixed_alarm_threshold_m_s": FIXED_THRESHOLD, "drive": prior["drive"], "filter": prior["filter"],
        "schema": {key: {"shape": shape, "dtype": str(data[key].dtype)} for key, shape in shapes.items()},
        "audit": {"episodes": n, "nominal_arms_verified": n,
                  "matched_control_prefixes": n - len(seeds) * len(FRICTIONS),
                  "cross_friction_initial_observations": len(seeds) * len(FRICTIONS)},
    })
    print(f"Archived {n} nominal episodes in {output / 'nominal.npz'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/tactile-feasibility-data-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        with TemporaryDirectory(prefix="tactile-feasibility-smoke-") as sample:
            collect(Path(sample), args.source, SMOKE_SEEDS, args.workers)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    collect(args.output, args.source, SEEDS, args.workers)


if __name__ == "__main__":
    main()
