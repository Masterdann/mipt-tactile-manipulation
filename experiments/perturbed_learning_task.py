"""Frozen perturbations and configurable supervision for policy A."""

import numpy as np

from record_rollout import MIN_SUPPORTING_FINGERS, STABLE_SAMPLES, SUPPORT_THRESHOLD_N, cube_contact_forces
from run_closed_loop import RECOVERY_SPEED_M_S, RECOVERY_STEPS
from run_pause_regrasp import CASES
from turn_learning_task import ACTION_DIM, TurningTask


DIAGNOSTICS = ("case_id", "pulse_start", "support_count", "palm_speed_m_s", "recovered", "joint_success",
               "base_reward", "support_reward", "motion_reward", "smooth_reward", "recovery_reward", "joint_reward")


class PerturbedTurningTask(TurningTask):
    def __init__(self, drive, pulses, weights):
        super().__init__(drive, weights)
        self.pulses = pulses
        self.step_s = self.raw.n_substeps * self.model.opt.timestep

    def reset(self, seed, *, record=False, case="control", start=26, reset_scene=None):
        self.case = case
        self.pulse_start = int(start)
        self.pulse = self.pulses[case]
        self.force = self.pulse.strength * np.asarray(self.pulse.direction)
        self.last_residual = np.zeros(ACTION_DIM)
        self.stable_streak = 0
        self.recovered = False
        self.relative_speed = np.nan
        state = super().reset(seed, record=record, reset_scene=reset_scene)
        self.previous_position = self._palm_position()
        return state

    def _force_at(self, frame):
        return self.force if self.pulse_start <= frame < self.pulse_start + self.pulse.duration else np.zeros(3)

    def _step_sim(self, action):
        self.data.xfrc_applied[self.cube, :3] = self._force_at(self.frame)
        try:
            return self.env.step(action)
        finally:
            self.data.xfrc_applied[self.cube, :3] = 0.

    def _record(self, action, nominal, reward):
        super()._record(action, nominal, reward)
        if self.trace is not None:
            self.trace[-1]["outgoing_pulse_world_n"] = self._force_at(self.frame)
            self.trace[-1]["relative_speed_m_s"] = self.relative_speed
            self.trace[-1]["recovered_by_deadline"] = self.recovered

    def _extra_reward(self, residual, goal):
        position = self._palm_position()
        speed = float(np.linalg.norm(position - self.previous_position) / self.step_s)
        self.previous_position, self.relative_speed = position, speed
        loads = cube_contact_forces(self.model, self.data, self.cube, self.contact_groups)
        support = np.count_nonzero(loads[:-1] >= SUPPORT_THRESHOLD_N)
        stable = support >= MIN_SUPPORTING_FINGERS and speed <= RECOVERY_SPEED_M_S and not self.dropped
        self.stable_streak = self.stable_streak + 1 if stable else 0
        at_deadline = self.frame == self.pulse_start + RECOVERY_STEPS
        if at_deadline:
            self.recovered = self.stable_streak >= STABLE_SAMPLES
        after = self.frame > self.pulse_start
        joint = self.recovered and goal
        weights = self.reward_weights
        support_deficit = max(0, MIN_SUPPORTING_FINGERS - support) / MIN_SUPPORTING_FINGERS
        smooth = float(np.square(residual - self.last_residual).mean())
        self.last_residual = residual.copy()
        terms = {
            "support_reward": weights["support"] * support_deficit,
            "motion_reward": weights["motion"] * min(speed / .15, 2.) * after,
            "smooth_reward": weights["smooth"] * smooth,
            "recovery_reward": weights["recovery"] * (at_deadline and self.recovered),
            "joint_reward": weights["joint"] * joint,
        }
        return sum(terms.values()), {**terms, "case_id": CASES.index(self.case), "pulse_start": self.pulse_start,
                                     "support_count": int(support), "palm_speed_m_s": speed,
                                     "recovered": self.recovered, "joint_success": joint}

    def step(self, residual):
        state, reward, done, info = super().step(residual)
        info["base_reward"] = reward - sum(info[key] for key in DIAGNOSTICS if key.endswith("_reward") and key != "base_reward")
        return state, reward, done, info
