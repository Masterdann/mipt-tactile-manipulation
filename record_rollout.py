"""Record and replay a short tactile trajectory from the Shadow Hand."""

import argparse
import csv
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw


ENV_ID = "HandManipulateBlockRotateZ_ContinuousTouchSensors-v1"
TOUCH_CHANNELS = 92
OBSERVATION_SIZE = 153
CONTACT_GROUPS = {"th": "Pulgar", "ff": "Índice", "mf": "Medio", "rf": "Anular", "lf": "Meñique", "pa": "Palma"}
SUPPORT_THRESHOLD_N = 0.05
MIN_SUPPORTING_FINGERS = 2
STABLE_SAMPLES = 3
LOSS_SAMPLES = 3
CONTACT_POINT_MIN_FORCE_N = 0.005
REPLAY_ATOL = 1e-10
PULSE_START_STEP = 15
PULSE_STEPS = 2
PULSE_FORCE_N = 0.5


@dataclass
class MotionTrace:
    cube_in_palm_m: np.ndarray
    cube_above_palm_m: np.ndarray
    finger_tangential_speed_m_s: np.ndarray
    palm_quat: np.ndarray
    cube_quat: np.ndarray


@dataclass
class Rollout:
    time: np.ndarray
    states: np.ndarray
    poses: np.ndarray
    contact_forces: np.ndarray
    applied_force: np.ndarray
    actions: np.ndarray
    end_flags: tuple[bool, bool]
    frames: list[Image.Image]
    motion: MotionTrace | None = None


def cube_contact_forces(model, data, cube_body, groups_by_body, tangential_speed=None):
    forces = np.zeros(len(CONTACT_GROUPS))
    wrench = np.empty(6)
    if tangential_speed is not None:
        cube_jacobian = np.empty((3, model.nv))
        finger_jacobian = np.empty_like(cube_jacobian)
    for index, contact in enumerate(data.contact):
        bodies = model.geom_bodyid[contact.geom]
        if cube_body not in bodies or contact.efc_address < 0:
            continue
        other_body = bodies[1] if bodies[0] == cube_body else bodies[0]
        group = groups_by_body.get(other_body)
        if group is not None:
            mujoco.mj_contactForce(model, data, index, wrench)
            forces[group] += wrench[0]
            if tangential_speed is not None and group < len(tangential_speed) and wrench[0] >= CONTACT_POINT_MIN_FORCE_N:
                # Project the two bodies' relative point velocity into the contact plane.
                mujoco.mj_jac(model, data, cube_jacobian, None, contact.pos, cube_body)
                mujoco.mj_jac(model, data, finger_jacobian, None, contact.pos, int(other_body))
                relative = (cube_jacobian - finger_jacobian) @ data.qvel
                normal = contact.frame[:3]
                speed = np.linalg.norm(relative - (relative @ normal) * normal)
                tangential_speed[group] = np.fmax(tangential_speed[group], speed)
    return forces


def support_events(contact_forces, *, threshold_n=SUPPORT_THRESHOLD_N):
    fingers = contact_forces[:, :-1]  # Palm forces are logged but do not count as fingers.
    counts = np.count_nonzero(fingers >= threshold_n, axis=1)
    onsets = np.zeros(len(counts), dtype=bool)
    stable_run = loss_run = 0
    armed = False
    for frame, count in enumerate(counts):
        if count >= MIN_SUPPORTING_FINGERS:
            stable_run += 1
            loss_run = 0
            armed = armed or stable_run >= STABLE_SAMPLES
        else:
            stable_run = 0
            loss_run += 1
            if armed and loss_run == LOSS_SAMPLES:
                onsets[frame - LOSS_SAMPLES + 1] = True
                armed = False
    return counts, onsets


def collect(env, seed, actions, *, render=False, pulse_force_n=0.0, pulse_start_step=PULSE_START_STEP,
            pulse_direction=(1.0, 0.0, 0.0), pulse_steps=PULSE_STEPS, policy=None, measure_motion=False,
            reset_scene=None, pulse_profile_n=None):
    direction = np.asarray(pulse_direction, dtype=float)
    if direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1.0):
        raise ValueError("pulse_direction must be a unit 3-vector")
    if pulse_steps < 1:
        raise ValueError("pulse_steps must be positive")
    if pulse_profile_n is not None:
        pulse_profile_n = np.asarray(pulse_profile_n, dtype=float)
        if (pulse_profile_n.shape != (pulse_steps,) or not np.isfinite(pulse_profile_n).all()
                or np.any(pulse_profile_n < 0) or not np.isfinite(pulse_force_n) or pulse_force_n != 0):
            raise ValueError("pulse_profile_n must contain one finite nonnegative magnitude per pulse step and replace pulse_force_n")
    observation, _ = env.reset(seed=seed) if reset_scene is None else reset_scene(env, seed)
    timestamps, states, poses, frames = [], [], [], []
    contact_forces, applied_force, executed_actions = [], [], []
    cube_in_palm, cube_above_palm, tangential_speeds = [], [], []
    palm_quats, cube_quats = [], []
    terminated = truncated = False
    model, data = env.unwrapped.model, env.unwrapped.data
    start_time = data.time
    cube_body = model.body("object").id
    palm_body = model.body("robot0:palm").id
    group_index = {prefix: i for i, prefix in enumerate(CONTACT_GROUPS)}
    groups_by_body = {}
    for body_id in range(model.nbody):
        robot, _, body_name = model.body(body_id).name.partition(":")
        prefix = body_name[:2]
        if robot == "robot0" and prefix in group_index:
            groups_by_body[body_id] = group_index[prefix]

    def record_sample():
        state = observation["observation"]
        if state.shape != (OBSERVATION_SIZE,):
            raise ValueError(f"Unexpected observation shape: {state.shape}")
        timestamps.append(data.time - start_time)
        states.append(state.copy())
        poses.append(observation["achieved_goal"].copy())
        tangential_speed = None
        if measure_motion:
            cube_from_palm = data.xpos[cube_body] - data.xpos[palm_body]
            cube_in_palm.append(data.xmat[palm_body].reshape(3, 3).T @ cube_from_palm)
            cube_above_palm.append(cube_from_palm[2])
            palm_quats.append(data.xquat[palm_body].copy())
            cube_quats.append(data.xquat[cube_body].copy())
            tangential_speed = np.full(len(CONTACT_GROUPS) - 1, np.nan)
            tangential_speeds.append(tangential_speed)
        contact_forces.append(cube_contact_forces(model, data, cube_body, groups_by_body, tangential_speed))
        if render:
            frame = Image.fromarray(env.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((8, 8, 191, 30), fill="#101820")
            draw.text((14, 12), f"Frame {len(frames):03d} | t = {timestamps[-1]:.3f} s", fill="white")
            frames.append(frame)

    record_sample()
    for step, action in enumerate(actions):
        if policy is not None:
            action = policy(observation["observation"][-TOUCH_CHANNELS:], action.copy())
        executed_actions.append(action.copy())
        pulse_index = step - pulse_start_step
        force = 0.0
        if 0 <= pulse_index < pulse_steps:
            force = pulse_force_n if pulse_profile_n is None else pulse_profile_n[pulse_index]
        data.xfrc_applied[cube_body, :3] = force * direction
        try:
            observation, _, terminated, truncated, _ = env.step(action)
        finally:
            data.xfrc_applied[cube_body, :3] = 0.0
        applied_force.append(force)
        record_sample()
        if terminated or truncated:
            break

    motion = None
    if measure_motion:
        motion = MotionTrace(np.stack(cube_in_palm), np.array(cube_above_palm), np.stack(tangential_speeds),
                             np.stack(palm_quats), np.stack(cube_quats))
    return Rollout(
        np.asarray(timestamps), np.stack(states), np.stack(poses), np.stack(contact_forces),
        np.asarray(applied_force), np.stack(executed_actions), (terminated, truncated), frames, motion,
    )


def save_run(output, seed, rollout):
    output.mkdir(parents=True, exist_ok=False)
    timestamps, states, poses, frames = rollout.time, rollout.states, rollout.poses, rollout.frames
    counts, onsets = support_events(rollout.contact_forces)
    tactile = states[:, -TOUCH_CHANNELS:]
    active = np.count_nonzero(tactile > 0, axis=1)
    peak = tactile.max(axis=1)
    np.savez_compressed(
        output / "trajectory.npz",
        time_s=timestamps,
        observation=states,
        tactile=tactile,
        cube_pose=poses,
        actions=rollout.actions,
        cube_contact_force_n=rollout.contact_forces,
        applied_world_x_force_n=rollout.applied_force,
        supporting_fingers=counts,
        support_loss_onset=onsets,
    )
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame", "time_s", "active_channels", "peak_touch_N", "cube_z_m",
            "supporting_fingers", "support_loss_onset", "incoming_world_x_force_N",
            *(f"cube_{group}_contact_N" for group in CONTACT_GROUPS),
        ])
        writer.writerows(zip(
            range(len(timestamps)), timestamps, active, peak, poses[:, 2], counts,
            onsets.astype(int), np.r_[0.0, rollout.applied_force], *rollout.contact_forces.T,
        ))

    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"Shadow Hand · trayectoria de diagnóstico · semilla {seed}")
    force_ax, active_ax, height_ax = figure.subplots(3, 1, sharex=True)
    force_ax.plot(timestamps, peak, color="#0f766e")
    force_ax.set_ylabel("Pico táctil (N)")
    active_ax.step(timestamps, active, where="post", color="#1d4ed8")
    active_ax.set_ylabel("Canales activos")
    active_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    height_ax.plot(timestamps, poses[:, 2], color="#a04a15")
    height_ax.set_ylabel("Altura del cubo (m)")
    height_ax.set_xlabel("Tiempo simulado (s)")
    for axis in (force_ax, active_ax, height_ax):
        axis.grid(alpha=0.25)
    figure.savefig(output / "signals.png", dpi=140)

    dt = float(np.diff(timestamps).mean())
    if frames:
        frames[0].save(
            output / "rollout.gif",
            save_all=True,
            append_images=frames[1:],
            duration=round(1000 * dt),
            loop=0,
        )

    terminated, truncated = rollout.end_flags
    metadata = {
        "environment": ENV_ID,
        "seed": seed,
        "control_step_s": dt,
        "executed_actions": len(rollout.actions),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "replay_atol": REPLAY_ATOL,
        "contact_groups": list(CONTACT_GROUPS),
        "support_loss_rule": {
            "min_force_n_per_finger": SUPPORT_THRESHOLD_N,
            "min_supporting_fingers": MIN_SUPPORTING_FINGERS,
            "stable_samples": STABLE_SAMPLES,
            "loss_samples": LOSS_SAMPLES,
        },
        "support_loss_frames": np.flatnonzero(onsets).tolist(),
        "pulse": {
            "axis": "world X",
            "force_n": float(rollout.applied_force[np.argmax(np.abs(rollout.applied_force))]),
            "action_steps_zero_based": np.flatnonzero(rollout.applied_force).tolist(),
        },
        "versions": {
            package: version(package)
            for package in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def assert_replay(first, replay):
    for field in ("time", "states", "poses", "contact_forces", "applied_force", "actions"):
        np.testing.assert_allclose(
            getattr(first, field), getattr(replay, field), rtol=0, atol=REPLAY_ATOL, equal_nan=False,
        )
    if first.end_flags != replay.end_flags:
        raise RuntimeError("The replay ended differently from the original rollout")
    if first.motion is not None:
        for field in ("cube_in_palm_m", "cube_above_palm_m", "finger_tangential_speed_m_s", "palm_quat", "cube_quat"):
            np.testing.assert_allclose(
                getattr(first.motion, field), getattr(replay.motion, field), rtol=0, atol=REPLAY_ATOL, equal_nan=True,
            )


def assert_shared_prefix(control, variant, last_frame):
    prefix = slice(0, last_frame + 1)
    for field in ("time", "states", "poses", "contact_forces"):
        np.testing.assert_allclose(
            getattr(control, field)[prefix], getattr(variant, field)[prefix], rtol=0, atol=REPLAY_ATOL,
        )


def plot_comparison(output, control, perturbed):
    figure = Figure(figsize=(10, 6), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle("Shadow Hand · pérdida de apoyo tras un pulso lateral")
    (control_ax, pulse_ax), (counts_ax, height_ax) = figure.subplots(2, 2, sharex=True)
    start = perturbed.time[PULSE_START_STEP]
    end = perturbed.time[PULSE_START_STEP + PULSE_STEPS]
    for axis, run, name in ((control_ax, control, "Sin pulso"), (pulse_ax, perturbed, "Con pulso")):
        for label, forces in zip(CONTACT_GROUPS.values(), run.contact_forces.T):
            axis.plot(run.time, forces, label=label, linestyle="--" if label == "Palma" else "-")
        axis.set_title(name)
        axis.set_ylabel("Fuerza normal (N)")
        axis.set_ylim(0, max(control.contact_forces.max(), perturbed.contact_forces.max()) * 1.1)
        counts, losses = support_events(run.contact_forces)
        counts_ax.step(run.time, counts, where="post", label=name)
        height_ax.plot(run.time, 1000 * (run.poses[:, 2] - run.poses[0, 2]), label=name)
        counts_ax.scatter(run.time[losses], counts[losses], color="#b91c1c", zorder=3)
    for axis in (pulse_ax, counts_ax, height_ax):
        axis.axvspan(start, end, color="#f59e0b", alpha=0.2)
    control_ax.legend(ncol=2, fontsize=8, loc="center right")
    counts_ax.axhline(MIN_SUPPORTING_FINGERS, color="0.5", linestyle=":")
    counts_ax.set_title("El punto rojo marca el inicio de la pérdida")
    counts_ax.set_ylabel("Dedos en apoyo")
    counts_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    counts_ax.legend()
    height_ax.set_ylabel("Cambio en altura del cubo (mm)")
    for axis in (counts_ax, height_ax):
        axis.set_xlabel("Tiempo simulado (s)")
    for axis in (control_ax, pulse_ax, counts_ax, height_ax):
        axis.grid(alpha=0.25)
    figure.savefig(output / "comparison.png", dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("runs/first-rollout"))
    parser.add_argument("--no-video", action="store_true", help="Run without an OpenGL context.")
    parser.add_argument("--compare-pulse", action="store_true", help="Add a matched rollout with a lateral pulse.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.compare_pulse and args.steps < PULSE_START_STEP + PULSE_STEPS:
        parser.error("--steps must cover the entire pulse when using --compare-pulse")
    if args.output.exists():
        parser.error("--output must be a new directory")

    gym.register_envs(gymnasium_robotics)
    render = not args.no_video
    env = gym.make(ENV_ID, render_mode="rgb_array" if render else None)
    try:
        actions = np.zeros((args.steps, *env.action_space.shape), dtype=env.action_space.dtype)
        control = collect(env, args.seed, actions, render=render)
        assert_replay(control, collect(env, args.seed, actions))
        if args.compare_pulse:
            perturbed = collect(env, args.seed, actions, render=render, pulse_force_n=PULSE_FORCE_N)
            assert_replay(perturbed, collect(env, args.seed, actions, pulse_force_n=PULSE_FORCE_N))
    finally:
        env.close()

    if args.compare_pulse:
        if len(perturbed.applied_force) < PULSE_START_STEP + PULSE_STEPS:
            raise RuntimeError("The episode ended before the pulse completed")
        assert_shared_prefix(control, perturbed, PULSE_START_STEP)
        save_run(args.output / "control", args.seed, control)
        save_run(args.output / "pulse", args.seed, perturbed)
        plot_comparison(args.output, control, perturbed)
        print(f"Both replays and their shared prefix verified; files saved to {args.output.resolve()}")
    else:
        save_run(args.output, args.seed, control)
        print(f"Replay verified across {len(control.time)} samples; files saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
