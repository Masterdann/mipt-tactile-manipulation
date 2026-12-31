"""Matched residual PPO ablation for tactile history and future support loss."""

import argparse
import csv
import json
import time
from collections import deque
from functools import partial
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.distributions import Normal

from perturbed_learning_task import DIAGNOSTICS, PerturbedTurningTask
from record_rollout import ENV_ID, LOSS_SAMPLES, MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES, TOUCH_CHANNELS
from record_rollout import SUPPORT_THRESHOLD_N, cube_contact_forces
from run_pause_regrasp import CASES, Drive, Pulse
from train_offline import HISTORY, HORIZON, average_precision
from train_turning_a import N_ENVS, ROLLOUT_STEPS, ActorCritic, collect_batch, optimize
from tune_turning_a import evaluate, evaluate_ramp, paired_test, write_json
from turn_learning_task import OBS_DIM


VARIANTS = ("A", "B", "C")
TRAIN_SEEDS = tuple(range(1700, 1860))
VAL_SEEDS = tuple(range(1900, 1912))
TEST_SEEDS = tuple(range(2000, 2032))
TRAINING_SEEDS = (26021, 26022, 26023)
UPDATES = 48
AUX_WEIGHT = .15
INPUT_SIZE = OBS_DIM + HISTORY * TOUCH_CHANNELS


def tactile_features(values):
    return np.clip(np.log1p(values), 0., 4.).astype(np.float32)


class HistoryTask(PerturbedTurningTask):
    def __init__(self, drive, pulses, weights, *, tactile):
        super().__init__(drive, pulses, weights)
        self.use_tactile = tactile
        self.no_tactile = np.zeros(HISTORY * TOUCH_CHANNELS, dtype=np.float32)

    def reset(self, seed, *, record=False, case="control", start=26, reset_scene=None):
        self.history = deque(maxlen=HISTORY)
        self.history_frame = -1
        self.exact_stable_streak = 0
        state = super().reset(seed, record=record, case=case, start=start, reset_scene=reset_scene)
        self._count_warmup_support()
        return state

    def _remember_tactile(self):
        if self.use_tactile and self.history_frame != self.frame:
            data = self.obs["observation"][-TOUCH_CHANNELS:]
            self.history.append(tactile_features(data))
            self.history_frame = self.frame

    def _count_warmup_support(self):
        loads = cube_contact_forces(self.model, self.data, self.cube, self.contact_groups)
        supported = np.count_nonzero(loads[:-1] >= SUPPORT_THRESHOLD_N) >= MIN_SUPPORTING_FINGERS
        self.exact_stable_streak = self.exact_stable_streak + 1 if supported else 0

    def _record(self, action, nominal, reward):
        if self.frame < PULSE_START_STEP:
            self._remember_tactile()
            if self.frame >= PULSE_START_STEP - STABLE_SAMPLES + 1:
                self._count_warmup_support()
        super()._record(action, nominal, reward)

    def _features(self):
        self._remember_tactile()
        tactile = np.concatenate(self.history) if self.use_tactile else self.no_tactile
        return np.concatenate([super()._features(), tactile])

    def _extra_reward(self, residual, goal):
        reward, parts = super()._extra_reward(residual, goal)
        parts["prior_stable"] = self.exact_stable_streak >= STABLE_SAMPLES
        supported = parts["support_count"] >= MIN_SUPPORTING_FINGERS
        self.exact_stable_streak = self.exact_stable_streak + 1 if supported else 0
        return reward, parts


class TactileActor(ActorCritic):
    def __init__(self):
        super().__init__()
        self.touch_encoder = nn.Sequential(nn.Linear(HISTORY * TOUCH_CHANNELS, 32, bias=False), nn.Tanh())
        self.touch_fusion = nn.Linear(32, 64, bias=False)
        nn.init.orthogonal_(self.touch_fusion.weight, gain=.1)
        self.auxiliary = nn.Linear(64, 1)

    def features(self, state):
        return self.encoder(state[..., :OBS_DIM]) + self.touch_fusion(self.touch_encoder(state[..., OBS_DIM:]))

    def forward(self, state):
        features = self.features(state)
        return Normal(self.actor(features), self.log_std.clamp(-2.5, .5).exp()), self.critic(features).squeeze(-1)

    def with_forecast(self, state):
        features = self.features(state)
        dist = Normal(self.actor(features), self.log_std.clamp(-2.5, .5).exp())
        return dist, self.critic(features).squeeze(-1), self.auxiliary(features).squeeze(-1)


def build_actor(seed):
    torch.manual_seed(seed)
    actor = TactileActor()
    with torch.no_grad():
        actor.actor.bias.copy_(torch.tensor([.10, .05, .05, .05, 0.]))
    torch.manual_seed(seed + 50000)
    return actor


def support_targets(batch):
    """Use future samples from one episode, with enough samples to confirm any onset."""
    support, done, eligible = batch["support_count"], batch["done"], batch["prior_stable"]
    mask = np.zeros_like(eligible, dtype=bool)
    labels = np.zeros_like(mask)
    span = HORIZON + LOSS_SAMPLES - 1
    count = len(support) - span + 1
    if count > 0:
        future_low = np.lib.stride_tricks.sliding_window_view(support < MIN_SUPPORTING_FINGERS, span, axis=0)
        uninterrupted = ~np.lib.stride_tricks.sliding_window_view(done, span - 1, axis=0)[:count].any(axis=-1)
        mask[:count] = eligible[:count] & uninterrupted
        loss = np.lib.stride_tricks.sliding_window_view(future_low, LOSS_SAMPLES, axis=-1).all(axis=-1)
        labels[:count] = loss.any(axis=-1) & mask[:count]
    return mask, labels


def draw_episode(env, rng):
    seed = int(rng.choice(TRAIN_SEEDS))
    return env.reset(seed, case=str(rng.choice(CASES)), start=int(rng.integers(22, 31)))


def train_trial(output, variant, seed, drive, pulses, weights):
    output.mkdir()
    (output / "training").mkdir()
    started = time.monotonic()
    checkpoint = output / "policy.pt"
    actor = build_actor(seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.0003)
    rng = np.random.default_rng(seed)
    task = partial(HistoryTask, tactile=variant != "A")
    envs = [task(drive, pulses, weights) for _ in range(N_ENVS)]
    logs = []
    weight = AUX_WEIGHT if variant == "C" else 0.
    try:
        observations = np.stack([draw_episode(env, rng) for env in envs])
        for update in range(1, UPDATES + 1):
            batch, observations, bootstrap = collect_batch(actor, envs, observations, rng,
                                                           reset_trial=draw_episode, extra_fields=(*DIAGNOSTICS, "prior_stable"))
            mask, labels = support_targets(batch)
            loss = optimize(actor, optimizer, batch, bootstrap, auxiliary_weight=weight, auxiliary_data=(mask, labels))
            np.savez_compressed(output / "training" / f"update-{update:03}.npz", **batch,
                                support_label_mask=mask, support_loss_next_horizon=labels)
            logs.append({"update": update, "mean_reward": float(batch["reward"].mean()), "loss": loss,
                         "episodes": int(batch["done"].sum()), "joint": int(batch["joint_success"].sum()),
                         "auxiliary_windows": int(mask.sum()), "positive_windows": int(labels.sum())})
    finally:
        for env in envs:
            env.close()
    torch.save(actor.state_dict(), checkpoint)
    with (output / "training-log.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=logs[0].keys())
        writer.writeheader()
        writer.writerows(logs)
    validation, _ = evaluate(drive, pulses, VAL_SEEDS, actor, output / "validation", raw_traces=False,
                             task_type=task, reward_weights=weights, include_forecast=variant == "C")
    trial = {"variant": variant, "training_seed": seed, "actions": UPDATES * N_ENVS * ROLLOUT_STEPS,
             "total_seconds": time.monotonic() - started, "validation": validation,
             "supervision_eligible_windows": sum(row["auxiliary_windows"] for row in logs),
             "supervision_positive_windows": sum(row["positive_windows"] for row in logs)}
    write_json(output / "trial.json", trial)
    print(f"{variant}/{seed}: {trial['actions']} actions, validation {validation['disturbed']['joint']}/36 joint successes", flush=True)
    return trial


def forecast_ap(path):
    with np.load(path) as trace:
        count = trace["supporting_fingers"]
        losses = trace["support_loss_onset"]
        forecast = trace["support_loss_forecast"]
    scores, labels = [], []
    for i, episode in enumerate(count):
        for frame in range(PULSE_START_STEP, len(episode) - HORIZON - LOSS_SAMPLES + 1):
            if np.all(episode[frame - STABLE_SAMPLES + 1:frame + 1] >= MIN_SUPPORTING_FINGERS):
                scores.append(forecast[i, frame])
                labels.append(losses[i, frame + 1:frame + HORIZON + 1].any())
    if not any(labels) or not np.isfinite(scores).all():
        raise RuntimeError("Auxiliary evaluation must contain positives and finite forecasts")
    return {"windows": len(labels), "positives": int(sum(labels)), "prevalence": float(np.mean(labels)),
            "average_precision": average_precision(np.array(labels), np.array(scores))}


def plot_results(output, nominal, ramp, test):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    centers = np.arange(len(CASES))
    colors = ("#667085", "#867396", "#b26833", "#367093", "#0f766e")
    means = [[entry["by_case"][case]["joint"] for case in CASES] for entry in (nominal, ramp)]
    replicas = {key: np.array([[entry["metrics"]["by_case"][case]["joint"] for case in CASES] for entry in test[key]])
                for key in VARIANTS}
    means.extend(replicas[key].mean(axis=0) for key in VARIANTS)
    for offset, label, values, color in zip(np.arange(-2, 3) * .15, ("Nominal", "Rampa fija", *VARIANTS), means, colors):
        ax.bar(centers + offset, values, .14, color=color, label=label)
        if label in VARIANTS:
            for i, row in enumerate(replicas[label]):
                ax.scatter(centers + offset + .023 * (i - 1), row, color="#253144", s=11, zorder=4)
    ax.set(title="Recuperación y giro exitoso en el mismo ensayo", ylabel="Éxitos sobre 32 semillas", xticks=centers,
           xticklabels=("Sin pulso", "Lateral", "Ascendente", "Oblicuo"))
    ax.legend(ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "test-joint-success.png", dpi=150)


def plot_example(output, test_rows):
    # Prefer an ascending-pulse trial where C and B differ in the joint outcome.
    choices = [(idx, k) for idx, replica in enumerate(test_rows["C"]) for k, row in enumerate(replica)
               if row["case"] == "upward" and row["joint_success"] != test_rows["B"][idx][k]["joint_success"]]
    if not choices:
        choices = [(0, k) for k, row in enumerate(test_rows["C"][0]) if row["case"] == "upward"]
    i, k = choices[0]
    seed = TRAINING_SEEDS[i]
    scene = test_rows["C"][i][k]
    fig = Figure(figsize=(9, 6), layout="constrained")
    fig.suptitle(f"Pulso ascendente · semilla {scene['seed']} · réplica {seed}")
    support_ax, forecast_ax, error_ax = fig.subplots(3, 1, sharex=True)
    for variant, color in zip(VARIANTS, ("#b26833", "#367093", "#0f766e")):
        with np.load(output / f"{variant}-{seed}" / "test" / "trajectories.npz") as trace:
            frames = trace["frame"][k]
            support = trace["supporting_fingers"][k]
            support_ax.step(frames, support, where="mid", label=variant, color=color)
            at_loss = trace["support_loss_onset"][k]
            support_ax.scatter(frames[at_loss], support[at_loss], marker="x", color=color, zorder=5)
            error_ax.plot(frames, trace["yaw_error_deg"][k], color=color)
            if variant == "C":
                forecast_ax.plot(frames, trace["support_loss_forecast"][k], color=color)
            forces = trace["outgoing_pulse_world_n"][k]
    pulse = np.flatnonzero(np.any(forces != 0, axis=1))
    for ax in (support_ax, forecast_ax, error_ax):
        ax.axvspan(pulse[0], pulse[-1] + 1, color="#8193ad", alpha=.17)
        ax.grid(alpha=.21)
    support_ax.set_ylabel("Dedos en apoyo")
    support_ax.legend(loc="upper right", ncol=3)
    forecast_ax.set(ylabel="Puntuación auxiliar de C", ylim=(0., 1.))
    error_ax.set(ylabel="Error de giro (°)", xlabel="Fotograma")
    fig.savefig(output / "test-example-by-frame.png", dpi=150)
    return {"seed": scene["seed"], "case": scene["case"], "training_seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning", type=Path, default=Path("runs/learn-turn-a-perturbed-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/tactile-abc-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output must be a new directory")
    previous = json.loads((args.tuning / "protocol.json").read_text(encoding="utf-8"))
    choice = json.loads((args.tuning / "selection-before-test.json").read_text(encoding="utf-8"))
    used = {seed for split in previous["split"].values() for seed in split}
    new = TRAIN_SEEDS + VAL_SEEDS + TEST_SEEDS
    if used.intersection(new) or len(set(new)) != len(new):
        raise ValueError("Training, validation and test seeds must be fresh and disjoint")
    chosen = next(trial for trial in choice["confirmation_trials"][choice["selected_recipe"]]
                  if trial["name"] == choice["selected_trials"][0])
    if chosen["initialization"] != "grasp":
        raise ValueError("The matched experiment expects the selected mild-grasp initialization")
    weights = chosen["weights"]
    frozen = previous["frozen"]
    drive = Drive(**frozen["drive"])
    pulses = {case: Pulse(**frozen["cases"][case]) for case in CASES}
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"environment": ENV_ID, "weights": weights, "initialization": chosen["initialization"],
                "tuning_source": str(args.tuning), "training_random_seeds": TRAINING_SEEDS,
                "scenario_seed_split": {"train": TRAIN_SEEDS, "validation": VAL_SEEDS, "test": TEST_SEEDS},
                "updates_per_trial": UPDATES, "actions_per_trial": UPDATES * N_ENVS * ROLLOUT_STEPS,
                "history_frames": HISTORY, "forecast_horizon_frames": HORIZON,
                "loss_confirmation_frames": LOSS_SAMPLES, "weight": {"A": 0., "B": 0., "C": AUX_WEIGHT},
                "auxiliary_positive_weight": 3., "pulse_config": frozen["cases"], "drive": frozen["drive"],
                "versions": {name: version(name) for name in ("mujoco", "numpy", "torch", "gymnasium-robotics")}}
    write_json(args.output / "protocol.json", protocol)
    start = time.monotonic()
    trials = []
    for seed in TRAINING_SEEDS:
        for variant in VARIANTS:
            output = args.output / f"{variant}-{seed}"
            trials.append(train_trial(output, variant, seed, drive, pulses, weights))
    selection = {"trials": trials, "checkpoint_rule": "last update for every replica",
                 "training_validation_seconds": time.monotonic() - start}
    write_json(args.output / "frozen-before-test.json", selection)
    print(f"Frozen all {len(trials)} policies. Evaluating matched reserved seeds.", flush=True)

    nominal, nominal_rows = evaluate(drive, pulses, TEST_SEEDS, None, args.output / "test-nominal",
                                    raw_traces=True, reward_weights=weights)
    ramp, ramp_rows = evaluate_ramp(drive, pulses, args.output / "test-fixed-ramp", seeds=TEST_SEEDS)
    test, test_rows = ({key: [] for key in VARIANTS} for _ in range(2))
    for trial in trials:
        seed, variant = trial["training_seed"], trial["variant"]
        folder = args.output / f"{variant}-{seed}"
        actor = build_actor(seed)
        actor.load_state_dict(torch.load(folder / "policy.pt", weights_only=True))
        metrics, rows = evaluate(drive, pulses, TEST_SEEDS, actor, folder / "test", raw_traces=True, reward_weights=weights,
                                 task_type=partial(HistoryTask, tactile=variant != "A"), include_forecast=variant == "C")
        forecast = forecast_ap(folder / "test" / "trajectories.npz") if variant == "C" else None
        test[variant].append({"seed": seed, "metrics": metrics, "forecast": forecast})
        test_rows[variant].append(rows)
    report = {**selection, "test_nominal": nominal, "test_fixed_ramp": ramp, "test": test,
              "paired": {"B_minus_A": paired_test(nominal_rows, test_rows["B"], base_runs=test_rows["A"]),
                         "C_minus_B": paired_test(nominal_rows, test_rows["C"], base_runs=test_rows["B"]),
                         "C_minus_A": paired_test(nominal_rows, test_rows["C"], base_runs=test_rows["A"]),
                         **{f"{v}_minus_ramp": paired_test(ramp_rows, test_rows[v]) for v in VARIANTS}},
              "elapsed_seconds_including_test": time.monotonic() - start}
    report["example"] = plot_example(args.output, test_rows)
    write_json(args.output / "summary.json", report)
    plot_results(args.output, nominal, ramp, test)
    print(f"Completed {len(trials)} matched trials. Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
