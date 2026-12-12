"""A proprioception-and-pose turning task with bounded residual hand actions."""

import gymnasium as gym
import mujoco
import numpy as np

from record_rollout import (
    CONTACT_GROUPS, ENV_ID, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES,
    cube_contact_forces, support_events,
)
from run_closed_loop import DROP_DEPTH_M, TARGET_DEG, TARGET_TOLERANCE_DEG, sustained_starts
from run_pause_regrasp import STEPS, PalmYaw, next_drive_value
from run_selective_recovery import ACTUATORS


ACTION_LIMIT = .22
ACTION_DIM = len(ACTUATORS)
OBS_DIM = 48 + 3 + 4 + 4
REWARD_WEIGHTS = {"error": -.05, "progress": .12, "control_effort": -.003, "goal": 1., "drop": -1.}


def turning_features(proprioception, position, palm, cube, yaw, drive_value, frame):
    joints = proprioception[:24]
    joint_speed = np.clip(proprioception[24:] * .1, -5., 5.)
    palm_inverse, relative = np.empty(4), np.empty(4)
    mujoco.mju_negQuat(palm_inverse, palm)
    mujoco.mju_mulQuat(relative, palm_inverse, cube)
    if relative[0] < 0:
        relative *= -1
    progress = (frame - PULSE_START_STEP) / (STEPS - PULSE_START_STEP)
    angles = np.array([yaw / 15., TARGET_DEG / 15., drive_value / .45, progress])
    return np.concatenate([joints, joint_speed, position * 10., relative, angles]).astype(np.float32)


class TurningTask:
    def __init__(self, drive, weights=None):
        self.env = gym.make(ENV_ID)
        self.raw = self.env.unwrapped
        self.model, self.data = self.raw.model, self.raw.data
        self.actuators = {key: self.model.actuator(name).id for key, name in ACTUATORS.items()}
        self.control_indices = list(self.actuators.values())
        self.nominal_joint = self.actuators[drive.digit]
        self.palm = self.model.body("robot0:palm").id
        self.cube = self.model.body("object").id
        self.drive = drive
        self.reward_weights = REWARD_WEIGHTS if weights is None else weights
        names = {prefix: i for i, prefix in enumerate(CONTACT_GROUPS)}
        self.contact_groups = {}
        for body_id in range(self.model.nbody):
            robot, _, body = self.model.body(body_id).name.partition(":")
            if robot == "robot0" and body[:2] in names:
                self.contact_groups[body_id] = names[body[:2]]

    def close(self):
        self.env.close()

    def reset(self, seed, *, record=False, reset_scene=None):
        self.seed = int(seed)
        self.obs, _ = self.env.reset(seed=self.seed) if reset_scene is None else reset_scene(self.env, self.seed)
        self.frame = 0
        self.anchor, self.trace = None, [] if record else None
        self.drive_value = 0.
        self.low_streak = self.goal_streak = 0
        self.dropped = False
        self.last_yaw = 0.
        self.last_error = TARGET_DEG
        zero = np.zeros(self.env.action_space.shape, dtype=self.env.action_space.dtype)
        while self.frame < PULSE_START_STEP:
            self._record(zero, zero, 0.)
            self.obs, _, done, truncated, _ = self.env.step(zero)
            if done or truncated:
                raise RuntimeError("Unexpected end while warming up the turn")
            self.frame += 1
        self.anchor = PalmYaw(self.data.xquat[self.palm], self.data.xquat[self.cube])
        return self._features()

    def _palm_position(self):
        world_delta = self.data.xpos[self.cube] - self.data.xpos[self.palm]
        return self.data.xmat[self.palm].reshape(3, 3).T @ world_delta

    def _features(self):
        # The installed Farama env packs 24 joint positions and then 24 joint velocities.
        return turning_features(self.obs["observation"][:48], self._palm_position(), self.data.xquat[self.palm],
                                self.data.xquat[self.cube], self.last_yaw, self.drive_value, self.frame)

    def _record(self, action, nominal, reward):
        if self.trace is None:
            return
        speed = np.full(ACTION_DIM, np.nan)
        loads = cube_contact_forces(self.model, self.data, self.cube, self.contact_groups, speed)
        self.trace.append({
            "frame": self.frame, "time_s": self.frame * self.raw.n_substeps * self.model.opt.timestep,
            "yaw_deg": self.last_yaw if self.anchor is not None else np.nan,
            "yaw_error_deg": self.last_error if self.anchor is not None else np.nan,
            "height_above_palm_m": self.data.xpos[self.cube, 2] - self.data.xpos[self.palm, 2],
            "relative_position_m": self._palm_position(), "palm_quat": self.data.xquat[self.palm].copy(),
            "cube_pose": self.obs["achieved_goal"].copy(), "observation": self.obs["observation"].copy(),
            "contact_force_n": loads, "finger_tangential_speed_m_s": speed,
            "executed_action": action.copy(), "nominal_action": nominal.copy(), "outgoing_reward": reward,
        })

    def _step_sim(self, action):
        return self.env.step(action)

    def _extra_reward(self, residual, goal):
        return 0., {}

    def step(self, residual):
        self.drive_value = next_drive_value(self.drive, self.drive_value, self.last_yaw)
        nominal = np.zeros(self.env.action_space.shape, dtype=self.env.action_space.dtype)
        nominal[self.nominal_joint] = self.drive.sign * self.drive_value
        action = nominal.copy()
        action[self.control_indices] = np.clip(action[self.control_indices] + ACTION_LIMIT * residual, -1., 1.)
        self._record(action, nominal, np.nan)
        self.obs, _, done, truncated, _ = self._step_sim(action)
        self.frame += 1
        self.last_yaw = self.anchor(self.data.xquat[self.palm], self.data.xquat[self.cube])
        error = abs((self.last_yaw - TARGET_DEG + 180.) % 360. - 180.)
        self.goal_streak = self.goal_streak + 1 if error <= TARGET_TOLERANCE_DEG else 0
        height = self.data.xpos[self.cube, 2] - self.data.xpos[self.palm, 2]
        self.low_streak = self.low_streak + 1 if height <= -DROP_DEPTH_M else 0
        falling_now = self.low_streak >= STABLE_SAMPLES and not self.dropped
        self.dropped = self.dropped or falling_now
        terminal = bool(self.frame >= STEPS or done or truncated)
        goal = terminal and self.goal_streak >= STABLE_SAMPLES and not self.dropped
        w = self.reward_weights
        reward = (w["error"] * min(error, 30.) / 15. + w["progress"] * (min(self.last_error, 30.) - min(error, 30.)) / 5.
                  + w["control_effort"] * float(np.mean(np.square(residual))) + w["goal"] * goal + w["drop"] * falling_now)
        bonus, diagnostics = self._extra_reward(residual, goal)
        reward += bonus
        self.last_error = error
        if self.trace is not None:
            self.trace[-1]["outgoing_reward"] = reward
            if terminal:
                self._record(np.full_like(action, np.nan), np.full_like(nominal, np.nan), np.nan)
        return self._features(), reward, terminal, {
            "seed": self.seed, "frame": self.frame, "goal": goal, "dropped": self.dropped, "yaw_error_deg": error, **diagnostics,
        }

    def arrays(self):
        arrays = {key: np.stack([sample[key] for sample in self.trace]) for key in self.trace[0]}
        support, onset = support_events(arrays["contact_force_n"])
        drops = sustained_starts(arrays["height_above_palm_m"] <= -DROP_DEPTH_M)
        arrays.update(supporting_fingers=support, support_loss_onset=onset,
                      drop_onset=np.isin(arrays["frame"], drops), low_support=support < MIN_SUPPORTING_FINGERS)
        return arrays
