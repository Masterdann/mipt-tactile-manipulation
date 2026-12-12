"""Qualify policy A on nominal turning before the tactile-control comparison."""

import argparse
import csv
import gzip
import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.distributions import Normal

from record_rollout import ENV_ID
from run_closed_loop import TARGET_DEG, TARGET_TOLERANCE_DEG
from run_pause_regrasp import Drive, STEPS
from turn_learning_task import ACTION_DIM, ACTION_LIMIT, OBS_DIM, REWARD_WEIGHTS, TurningTask


TRAIN_SEEDS = tuple(range(900, 980))
VALIDATION_SEEDS = tuple(range(1000, 1024))
TEST_SEEDS = tuple(range(1100, 1140))
INIT_SEED = 13017
N_ENVS = 8
ROLLOUT_STEPS = 128
UPDATES = 64
VALIDATE_EVERY = 8
GAMMA = .99
GAE_LAMBDA = .95
CLIP = .2
OPT_EPOCHS = 4
MINIBATCH = 256


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(OBS_DIM, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, ACTION_DIM)
        self.critic = nn.Linear(64, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), float(np.log(.35))))

    def forward(self, state):
        features = self.encoder(state)
        return Normal(self.actor(features), self.log_std.clamp(-2.5, .5).exp()), self.critic(features).squeeze(-1)


def action_logprob(distribution, raw):
    log_jacobian = 2 * (np.log(2.) - raw - nn.functional.softplus(-2 * raw))
    return (distribution.log_prob(raw) - log_jacobian).sum(dim=-1)


def choose_seed(rng):
    return int(rng.choice(TRAIN_SEEDS))


@torch.no_grad()
def collect_batch(model, envs, observations, rng, *, reset_trial=None, extra_fields=()):
    records = {key: [] for key in ("state", "raw", "action", "logprob", "value", "reward", "done", "seed", "frame",
                                   "next_yaw_deg", "next_yaw_error_deg", "next_height_m", "goal", "dropped")}
    for field in extra_fields:
        records[field] = []
    for _ in range(ROLLOUT_STEPS):
        recorded_state = torch.from_numpy(observations)
        distribution, values = model(recorded_state)
        raw = distribution.sample()
        action = raw.tanh()
        log_prob = action_logprob(distribution, raw)
        rewards, dones, seeds, frames, yaw, errors, heights, goals, drops, states = ([] for _ in range(10))
        diagnostics = {field: [] for field in extra_fields}
        for env, command in zip(envs, action.numpy()):
            state, reward, done, info = env.step(command)
            rewards.append(reward)
            dones.append(done)
            seeds.append(info["seed"])
            frames.append(info["frame"])
            yaw.append(env.last_yaw)
            errors.append(info["yaw_error_deg"])
            heights.append(env.data.xpos[env.cube, 2] - env.data.xpos[env.palm, 2])
            goals.append(info["goal"])
            drops.append(info["dropped"])
            for field in extra_fields:
                diagnostics[field].append(info[field])
            if done:
                state = reset_trial(env, rng) if reset_trial is not None else env.reset(choose_seed(rng))
            states.append(state)
        values_by_key = (recorded_state.numpy(), raw.numpy(), action.numpy(), log_prob.numpy(), values.numpy(), rewards,
                         dones, seeds, frames, yaw, errors, heights, goals, drops, *diagnostics.values())
        for key, values in zip(records, values_by_key):
            records[key].append(values)
        observations = np.stack(states)
    packed = {key: np.asarray(values) for key, values in records.items()}
    _, bootstrap = model(torch.from_numpy(observations))
    return packed, observations, bootstrap.numpy()


def generalized_advantage(batch, bootstrap):
    value = batch["value"]
    advantage = np.zeros_like(value)
    carry = np.zeros_like(bootstrap)
    future = bootstrap
    for step in range(len(value) - 1, -1, -1):
        alive = ~batch["done"][step]
        delta = batch["reward"][step] + GAMMA * future * alive - value[step]
        carry = delta + GAMMA * GAE_LAMBDA * alive * carry
        advantage[step] = carry
        future = value[step]
    return advantage, value + advantage


def optimize(model, optimizer, batch, bootstrap, *, auxiliary_weight=0., auxiliary_data=None):
    advantage, target = generalized_advantage(batch, bootstrap)
    flattened = {key: torch.from_numpy(batch[key].reshape((-1, *batch[key].shape[2:])))
                 for key in ("state", "raw", "logprob")}
    a = torch.from_numpy(advantage.ravel())
    a = (a - a.mean()) / a.std().clamp_min(1e-6)
    target = torch.from_numpy(target.ravel())
    if auxiliary_data is not None:
        eligible, labels = (torch.from_numpy(array.ravel()) for array in auxiliary_data)
        positive_weight = torch.tensor(3.)
    last_loss = None
    for _ in range(OPT_EPOCHS):
        for index in torch.randperm(len(a)).split(MINIBATCH):
            state = flattened["state"][index]
            if auxiliary_data is None:
                dist, value = model(state)
            else:
                dist, value, logits = model.with_forecast(state)
            ratio = (action_logprob(dist, flattened["raw"][index]) - flattened["logprob"][index]).exp()
            loss_pi = -torch.min(ratio * a[index], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * a[index]).mean()
            loss_v = nn.functional.mse_loss(value, target[index])
            last_loss = loss_pi + .5 * loss_v - .001 * dist.entropy().sum(dim=-1).mean()
            if auxiliary_data is not None:
                valid = eligible[index]
                error = nn.functional.binary_cross_entropy_with_logits(logits, labels[index].float(),
                                                                       pos_weight=positive_weight, reduction="none")
                last_loss = last_loss + auxiliary_weight * (error * valid).sum() / valid.sum().clamp_min(1)
            optimizer.zero_grad()
            last_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
    return float(last_loss.item())


@torch.no_grad()
def evaluate(env, seeds, model, directory):
    totals = []
    batches = {}
    directory.mkdir(parents=True, exist_ok=False)
    columns = ("seed", "frame", "time_s", "yaw_deg", "yaw_error_deg", "height_above_palm_m", "supporting_fingers",
               "support_loss_onset", "drop_onset", "outgoing_reward")
    with gzip.open(directory / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for seed in seeds:
            state = env.reset(seed, record=True)
            terminal = False
            while not terminal:
                action = np.zeros(ACTION_DIM, dtype=np.float32)
                if model is not None:
                    distribution, _ = model(torch.from_numpy(state))
                    action = distribution.mean.tanh().numpy()
                state, _, terminal, info = env.step(action)
            arrays = env.arrays()
            writer.writerows((seed, *sample) for sample in zip(*(arrays[key] for key in columns[1:])))
            for name, value in arrays.items():
                batches.setdefault(name, []).append(value)
            totals.append({"seed": seed, "goal": bool(info["goal"]), "dropped": bool(info["dropped"]),
                           "final_error": info["yaw_error_deg"], "frames": len(arrays["frame"]),
                           "sustained_losses": int(np.count_nonzero(arrays["support_loss_onset"]))})
    np.savez_compressed(directory / "trajectories.npz", seeds=seeds, **{key: np.stack(values) for key, values in batches.items()})
    return totals


def aggregate(rows):
    return {"episodes": len(rows), "goals": sum(row["goal"] for row in rows), "drops": sum(row["dropped"] for row in rows),
            "final_error_mean_deg": float(np.mean([row["final_error"] for row in rows])),
            "sustained_losses": sum(row["sustained_losses"] for row in rows)}


def paired_results(reference, learned):
    if [row["seed"] for row in reference] != [row["seed"] for row in learned]:
        raise ValueError("Evaluation seeds must be paired")
    indices = np.random.default_rng(411).integers(0, len(reference), size=(5000, len(reference)))
    report = {}
    for name in ("goal", "dropped", "final_error", "sustained_losses"):
        delta = np.array([float(b[name]) - float(a[name]) for a, b in zip(reference, learned)])
        report[name] = {"delta": float(delta.mean()), "ci_95": np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()}
    return report


def plot_results(output, log, reference):
    figure = Figure(figsize=(8, 4), layout="constrained")
    axis = figure.subplots()
    x = [row["training_actions"] for row in log]
    axis.plot(x, [row["goals"] for row in log], color="#087a68", marker="o", label="PPO con propiocepción y pose")
    axis.axhline(reference["goals"], color="#475569", ls="--", label="Controlador nominal")
    axis.set(title="Progreso en las semillas de validación", xlabel="Acciones de entrenamiento",
             ylabel=f"Giros exitosos de {reference['episodes']}", ylim=(0, reference["episodes"] + 1))
    axis.grid(alpha=.22)
    axis.legend(loc="lower right")
    figure.savefig(output / "validation-curve.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/pause-regrasp-v2"))
    parser.add_argument("--output", type=Path, default=Path("runs/learn-turn-a-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if len(set(TRAIN_SEEDS + VALIDATION_SEEDS + TEST_SEEDS)) != len(TRAIN_SEEDS + VALIDATION_SEEDS + TEST_SEEDS):
        raise ValueError("Seed splits overlap")
    frozen = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    drive = Drive(**frozen["drive"])
    torch.manual_seed(INIT_SEED)
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "training").mkdir()
    (args.output / "protocol.json").write_text(json.dumps({
        "environment": ENV_ID, "seeds": {"train": TRAIN_SEEDS, "validation": VALIDATION_SEEDS, "test": TEST_SEEDS},
        "warm_start_drive": frozen["drive"], "target_yaw_deg": TARGET_DEG, "goal_tolerance_deg": TARGET_TOLERANCE_DEG,
        "steps": STEPS, "pulse": False, "action_limit": ACTION_LIMIT, "rewards": REWARD_WEIGHTS,
        "training_seed": INIT_SEED, "planned_actions": UPDATES * N_ENVS * ROLLOUT_STEPS,
        "decision_batch": [ROLLOUT_STEPS, N_ENVS], "validate_every_updates": VALIDATE_EVERY,
        "optimizer": {"learning_rate": .0003, "clip": CLIP, "epochs": OPT_EPOCHS, "minibatch": MINIBATCH,
                      "gamma": GAMMA, "gae_lambda": GAE_LAMBDA},
        "versions": {name: version(name) for name in ("mujoco", "numpy", "torch", "gymnasium-robotics")},
    }, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(INIT_SEED)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    envs = [TurningTask(drive) for _ in range(N_ENVS)]
    evaluator = TurningTask(drive)
    update_log, validation = [], []
    try:
        base_val_rows = evaluate(evaluator, VALIDATION_SEEDS, None, args.output / "validation-nominal")
        reference_val = aggregate(base_val_rows)
        validation.append({"update": 0, "training_actions": 0, **reference_val})
        best_key = (reference_val["goals"], -reference_val["final_error_mean_deg"])
        best_update = 0
        best = {key: param.detach().clone() for key, param in model.state_dict().items()}
        observations = np.stack([env.reset(choose_seed(rng)) for env in envs])
        for update in range(1, UPDATES + 1):
            batch, observations, bootstrap = collect_batch(model, envs, observations, rng)
            loss = optimize(model, optimizer, batch, bootstrap)
            np.savez_compressed(args.output / "training" / f"update-{update:03}.npz", **batch)
            update_log.append({"update": update, "mean_reward": float(batch["reward"].mean()),
                               "finished_episodes": int(batch["done"].sum()), "training_goals": int(batch["goal"].sum()),
                               "last_loss": loss})
            if update % VALIDATE_EVERY == 0:
                val = aggregate(evaluate(evaluator, VALIDATION_SEEDS, model, args.output / f"validation-{update:03}"))
                validation.append({"update": update, "training_actions": update * N_ENVS * ROLLOUT_STEPS, **val})
                record = (val["goals"], -val["final_error_mean_deg"])
                torch.save(model.state_dict(), args.output / f"checkpoint-{update:03}.pt")
                if record > best_key:
                    best_key, best_update = record, update
                    best = {key: param.detach().clone() for key, param in model.state_dict().items()}
                print(f"Update {update:02}/{UPDATES}: validation goals {val['goals']}/{len(VALIDATION_SEEDS)}", flush=True)

        torch.save(best, args.output / "policy-a.pt")
        model.load_state_dict(best)
        reference = evaluate(evaluator, TEST_SEEDS, None, args.output / "test-nominal")
        learned = evaluate(evaluator, TEST_SEEDS, model, args.output / "test-learned")
    finally:
        evaluator.close()
        for env in envs:
            env.close()

    report = {"selected_update": best_update, "training_actions": UPDATES * N_ENVS * ROLLOUT_STEPS,
              "validation": validation, "test_nominal": aggregate(reference), "test_learned": aggregate(learned),
              "paired_test": paired_results(reference, learned), "test_episodes": {"nominal": reference, "learned": learned}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "training-log.csv").open("w", encoding="utf-8", newline="") as file:
        log = csv.DictWriter(file, fieldnames=update_log[0].keys())
        log.writeheader()
        log.writerows(update_log)
    plot_results(args.output, validation, reference_val)
    print(f"Selected update {best_update}. Test success {report['test_nominal']['goals']} -> {report['test_learned']['goals']}.")


if __name__ == "__main__":
    main()
