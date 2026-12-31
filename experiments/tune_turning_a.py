"""Tune residual PPO initializations and rewards on validation, then test once."""

import argparse
import csv
import gzip
import json
import time
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn

from collect_offline import sensor_groups
from perturbed_learning_task import DIAGNOSTICS, PerturbedTurningTask
from record_rollout import ENV_ID
from run_closed_loop import compute_outcomes
from run_pause_regrasp import ACTUATORS, CASES, STEPS, Drive, Pulse
from run_resume_ramp import episode_for
from train_turning_a import N_ENVS, ROLLOUT_STEPS, ActorCritic, collect_batch, optimize
from turn_learning_task import ACTION_DIM, REWARD_WEIGHTS


TRAIN_SEEDS = tuple(range(1300, 1420))
VAL_SEEDS = tuple(range(1430, 1442))
TEST_SEEDS = tuple(range(1500, 1532))
SCREEN_SEED = 16001
REPLICATES = (16021, 16022, 16023)
INITIALIZATIONS = ("zero", "grasp", "orthogonal")
SCREEN_UPDATES = 16
MAX_CONFIRM_UPDATES = 48
MIN_CONFIRM_UPDATES = 16
TIME_LIMIT_S = 600.
ACTIONS_PER_UPDATE = N_ENVS * ROLLOUT_STEPS
TURN_REWARD = {**REWARD_WEIGHTS, "support": 0., "motion": 0., "smooth": 0., "recovery": 0., "joint": 0.}
BALANCED_REWARD = {**TURN_REWARD, "support": -.035, "motion": -.010, "smooth": -.005,
                   "recovery": .35, "joint": .60, "drop": -1.60}


def build_actor(initialization, seed):
    torch.manual_seed(seed)
    actor = ActorCritic()
    with torch.no_grad():
        if initialization == "grasp":
            actor.actor.bias.copy_(torch.tensor([.10, .05, .05, .05, 0.]))
        elif initialization == "orthogonal":
            nn.init.orthogonal_(actor.actor.weight, gain=.08)
    torch.manual_seed(seed + 50000)
    return actor


def draw_episode(env, rng):
    seed = int(rng.choice(TRAIN_SEEDS))
    return env.reset(seed, case=str(rng.choice(CASES)), start=int(rng.integers(22, 31)))


def evaluation_start(seed):
    return int(np.random.default_rng(np.random.SeedSequence([seed, 9])).integers(22, 31))


def aggregate(rows):
    def calculate(entries):
        return {"episodes": len(entries), "goals": sum(row["goal"] for row in entries),
                "recoveries": sum(row["recovered"] for row in entries), "joint": sum(row["joint_success"] for row in entries),
                "drops": sum(row["dropped"] for row in entries), "losses": sum(row["losses"] for row in entries),
                "mean_final_yaw_error_deg": float(np.mean([row["error_deg"] for row in entries]))}
    return {"disturbed": calculate([row for row in rows if row["case"] != "control"]),
            "by_case": {case: calculate([row for row in rows if row["case"] == case]) for case in CASES}}


@torch.no_grad()
def evaluate(drive, pulses, seeds, actor, output, *, raw_traces, task_type=PerturbedTurningTask,
             reward_weights=BALANCED_REWARD, include_forecast=False, configure_reset=None):
    output.mkdir(parents=True, exist_ok=False)
    env = task_type(drive, pulses, reward_weights)
    rows, records = [], {}
    cols = ("frame", "time_s", "yaw_error_deg", "supporting_fingers", "support_loss_onset", "drop_onset",
            "relative_speed_m_s", "recovered_by_deadline", "outgoing_reward")
    if include_forecast:
        cols = (*cols, "support_loss_forecast")
    try:
        reset_scene = configure_reset(env.model) if configure_reset is not None else None
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["seed", "case", "pulse_start", *cols, "pulse_x_n", "pulse_y_n", "pulse_z_n"])
            for seed in seeds:
                start = evaluation_start(seed)
                for case in CASES:
                    state = env.reset(seed, record=True, case=case, start=start, reset_scene=reset_scene)
                    done = False
                    forecast = []
                    while not done:
                        action = np.zeros(ACTION_DIM, dtype=np.float32)
                        if include_forecast:
                            dist, _, logit = actor.with_forecast(torch.from_numpy(state))
                            action = dist.mean.tanh().numpy()
                            forecast.append(float(logit.sigmoid().item()))
                        elif actor is not None:
                            action = actor(torch.from_numpy(state))[0].mean.tanh().numpy()
                        state, _, done, info = env.step(action)
                    trace = env.arrays()
                    if include_forecast:
                        trace["support_loss_forecast"] = np.r_[np.full(len(trace["frame"]) - len(forecast) - 1, np.nan), forecast, np.nan]
                    writer.writerows((seed, case, start, *sample)
                                     for sample in zip(*(trace[key] for key in cols), *trace["outgoing_pulse_world_n"].T))
                    if raw_traces:
                        for key, array in trace.items():
                            records.setdefault(key, []).append(array)
                    rows.append({"seed": seed, "case": case, "pulse_start": start, "goal": bool(info["goal"]),
                                 "dropped": bool(info["dropped"]), "recovered": bool(info["recovered"]),
                                 "joint_success": bool(info["joint_success"]), "error_deg": float(info["yaw_error_deg"]),
                                 "losses": int(np.count_nonzero(trace["support_loss_onset"])), "frames": len(trace["frame"])})
    finally:
        env.close()
    if raw_traces:
        np.savez_compressed(output / "trajectories.npz", seeds=[row["seed"] for row in rows],
                            cases=[row["case"] for row in rows], **{key: np.stack(arrays) for key, arrays in records.items()})
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return aggregate(rows), rows


def evaluate_ramp(drive, pulses, output, *, seeds=TEST_SEEDS, configure_reset=None):
    output.mkdir(parents=True, exist_ok=False)
    env = gym.make(ENV_ID)
    raw = env.unwrapped
    hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
    groups = sensor_groups(raw)
    indices = {key: raw.model.actuator(name).id for key, name in ACTUATORS.items()}
    rows = []
    try:
        reset_scene = configure_reset(raw.model) if configure_reset is not None else None
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["seed", "case", "pulse_start", "frame", "time_s", "mode", "yaw_error_deg", "supporting_fingers",
                             "support_loss_onset", "drop_onset", "relative_speed_m_s", "pulse_x_n", "pulse_y_n", "pulse_z_n"])
            for seed in seeds:
                start = evaluation_start(seed)
                for case, pulse in pulses.items():
                    run, agent, yaw = episode_for(env, seed, hold, "ramp", drive, groups, indices, start, pulse,
                                                  reset_scene=reset_scene)
                    metrics, signals = compute_outcomes(run, start, yaw=yaw)
                    goal, recovered = metrics["goal_reached"], metrics["recovered_by_deadline"]
                    forces = np.vstack((run.applied_force[:, None] * np.asarray(pulse.direction), np.zeros(3)))
                    writer.writerows((seed, case, start, *sample) for sample in zip(
                        range(len(run.time)), run.time, [*agent.modes, "terminal"], signals["yaw_error_deg"],
                        signals["supporting_fingers"], signals["support_loss_onset"], signals["drop_started"],
                        signals["cube_relative_speed_m_s"], *forces.T,
                    ))
                    rows.append({"seed": seed, "case": case, "pulse_start": start, "goal": goal,
                                 "dropped": metrics["dropped"], "recovered": recovered,
                                 "joint_success": recovered and goal, "error_deg": metrics["final_yaw_error_deg"],
                                 "losses": int(signals["support_loss_onset"].sum()), "frames": len(run.time)})
    finally:
        env.close()
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return aggregate(rows), rows


def score(metrics):
    p = metrics["disturbed"]
    return p["joint"], -p["drops"], p["recoveries"], -p["mean_final_yaw_error_deg"]


def retune(weights, nominal, best):
    changed = dict(weights)
    nominal, best = nominal["disturbed"], best["disturbed"]
    if best["drops"] > nominal["drops"] or best["recoveries"] < nominal["recoveries"]:
        changed.update(drop=min(weights["drop"] * 1.35, -1.7), support=min(weights["support"] * 1.35, -.045),
                       motion=min(weights["motion"] * 1.35, -.014), recovery=max(weights["recovery"] * 1.35, .50),
                       joint=max(weights["joint"], .65))
        reason = "Validation favored stronger stabilization to improve recovery and reduce drops."
    elif best["goals"] < nominal["goals"] or best["recoveries"] > best["joint"]:
        changed.update(goal=weights["goal"] + .35, joint=max(weights["joint"] + .35, .80),
                       progress=weights["progress"] + .03, support=min(weights["support"], -.02),
                       smooth=min(weights["smooth"], -.003))
        reason = "Validation showed recoveries that rarely finished the turn. Increase joint completion and angular progress."
    else:
        changed.update(smooth=weights["smooth"] - .006, support=min(weights["support"], -.02),
                       joint=max(weights["joint"] + .20, .60))
        reason = "Validation matched the primary outcomes. Favor smoother corrections and joint completion."
    return changed, reason


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train_trial(root, name, initialization, seed, weights, updates, drive, pulses, deadline):
    output = root / name
    output.mkdir()
    (output / "training").mkdir()
    trial = {"name": name, "initialization": initialization, "seed": seed, "weights": weights,
             "planned_updates": updates, "training_actions": 0, "status": "incomplete"}
    write_json(output / "trial.json", trial)
    started = time.monotonic()
    actor = build_actor(initialization, seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=.0003)
    rng = np.random.default_rng(seed)
    envs = [PerturbedTurningTask(drive, pulses, weights) for _ in range(N_ENVS)]
    logs = []
    try:
        observations = np.stack([draw_episode(env, rng) for env in envs])
        for update in range(1, updates + 1):
            if time.monotonic() >= deadline:
                break
            batch, observations, bootstrap = collect_batch(actor, envs, observations, rng,
                                                           reset_trial=draw_episode, extra_fields=DIAGNOSTICS)
            loss = optimize(actor, optimizer, batch, bootstrap)
            np.savez_compressed(output / "training" / f"update-{update:03}.npz", **batch)
            logs.append({"update": update, "mean_reward": float(batch["reward"].mean()), "loss": loss,
                         "episodes": int(batch["done"].sum()), "joint": int(batch["joint_success"].sum()),
                         **{key: float(batch[key].mean()) for key in DIAGNOSTICS if key.endswith("_reward")}})
            trial["training_actions"] = update * ACTIONS_PER_UPDATE
    finally:
        for env in envs:
            env.close()
    torch.save(actor.state_dict(), output / "policy.pt")
    if logs:
        with (output / "training-log.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=logs[0].keys())
            writer.writeheader()
            writer.writerows(logs)
    ppo_wall = time.monotonic() - started
    if len(logs) == updates and time.monotonic() < deadline:
        metrics, _ = evaluate(drive, pulses, VAL_SEEDS, actor, output / "validation", raw_traces=False)
        trial.update(status="complete", validation=metrics)
    trial.update(training_seconds=ppo_wall, total_seconds=time.monotonic() - started)
    write_json(output / "trial.json", trial)
    outcome = score(trial["validation"])[:3] if trial["status"] == "complete" else "incomplete"
    print(f"{name}: {trial['training_actions']} actions in {trial['total_seconds']:.1f} s, validation (joint, -drops, recovery) {outcome}", flush=True)
    return trial


def averaged_validation(trials):
    mean = {}
    for label in ("disturbed", *CASES):
        complete = [trial["validation"][label] if label == "disturbed" else trial["validation"]["by_case"][label] for trial in trials]
        mean[label] = {key: float(np.mean([entry[key] for entry in complete])) for key in complete[0]}
    return {"disturbed": mean.pop("disturbed"), "by_case": mean}


def paired_test(nominal, learned_runs, *, base_runs=None):
    ref = {(row["seed"], row["case"]): row for row in nominal}
    runs = [{(row["seed"], row["case"]): row for row in candidate} for candidate in learned_runs]
    if any(set(table) != set(ref) for table in runs):
        raise ValueError("Every frozen policy must use the same test pairs")
    paired = [ref] * len(runs) if base_runs is None else [{(row["seed"], row["case"]): row for row in candidate}
                                                        for candidate in base_runs]
    if len(paired) != len(runs) or any(set(table) != set(ref) for table in paired):
        raise ValueError("Each learned policy must have one matching reference")
    seeds = sorted({seed for seed, _ in ref})
    rng = np.random.default_rng(2023)
    indices = rng.integers(0, len(seeds), size=(5000, len(seeds)))
    results = {}
    for condition in ("disturbed", *CASES):
        cases = CASES[1:] if condition == "disturbed" else (condition,)
        effects = {}
        for metric in ("joint_success", "dropped", "recovered", "goal", "error_deg", "losses"):
            diffs = np.array([[np.mean([float(run[s, case][metric]) - float(base[s, case][metric]) for case in cases])
                               for s in seeds] for run, base in zip(runs, paired)])
            mean = diffs.mean(axis=0)
            effects[metric] = {"mean_delta": float(mean.mean()), "deltas_by_training_seed": diffs.mean(axis=1).tolist(),
                               "paired_seed_ci_95": np.quantile(mean[indices].mean(axis=1), [.025, .975]).tolist()}
        results[condition] = effects
    return results


def plot_results(output, nominal, finalists, test, ramp=None):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    positions = np.arange(len(CASES))
    values = [nominal["by_case"][case]["joint"] for case in CASES]
    ax.bar(positions - .25, values, width=.24, color="#8091a6", label="Controlador nominal")
    if ramp is not None:
        ax.bar(positions, [ramp["by_case"][case]["joint"] for case in CASES], width=.24, color="#8752a2", label="Rampa fija")
    results = np.array([[result["metrics"]["by_case"][case]["joint"] for case in CASES] for result in test])
    ax.bar(positions + .25, results.mean(axis=0), width=.24, color="#087a68", label="PPO A · media de réplicas")
    for i, row in enumerate(results):
        ax.scatter(positions + .25 + .04 * (i - (len(finalists) - 1) / 2), row, color="#0d413a", s=20, zorder=4)
    ax.set(title="Recuperación y giro exitoso en el mismo ensayo", ylabel=f"Éxitos sobre {len(TEST_SEEDS)} semillas",
           xticks=positions, xticklabels=["Sin pulso", "Lateral", "Ascendente", "Oblicuo"])
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "test-joint-success.png", dpi=150)


def plot_validation(output, report):
    fig = Figure(figsize=(9, 4), layout="constrained")
    screen_ax, confirm_ax = fig.subplots(1, 2, sharey=True)
    screen = {trial["name"]: trial["validation"]["disturbed"]["joint"] for trial in report["screen"] if trial["status"] == "complete"}
    labels = ["Ajuste nulo", "Cierre leve", "Ortogonal"]
    x = np.arange(len(labels))
    for offset, recipe, color, label in ((-.18, "turn", "#8495ab", "Giro"), (.18, "balanced", "#0f766e", "Equilibrada")):
        screen_ax.bar(x + offset, [screen.get(f"screen-{name}-{recipe}", np.nan) for name in INITIALIZATIONS],
                      .31, color=color, label=label)
    screen_ax.set(title="Cribado por inicialización", xticks=x, xticklabels=labels, ylabel="Éxitos conjuntos con pulso · de 36")
    screen_ax.legend(fontsize=8, loc="upper left")
    for i, recipe in enumerate(("fixed", "retuned")):
        values = [trial["validation"]["disturbed"]["joint"] for trial in report["confirmation_trials"][recipe]
                  if trial["seed"] in report["matched_confirmation_seeds"] and trial["status"] == "complete"]
        if values:
            confirm_ax.scatter(i + np.linspace(-.08, .08, len(values)), values, color="#0f766e", zorder=3)
            confirm_ax.hlines(np.mean(values), i - .19, i + .19, color="#26344b", linewidth=2)
    confirm_ax.set(title="Confirmación por semilla", xticks=[0, 1], xticklabels=["Fija", "Reajustada"], xlim=(-.5, 1.5))
    for ax in (screen_ax, confirm_ax):
        ax.axhline(report["validation_nominal"]["disturbed"]["joint"], color=".4", linestyle=":")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "validation-selection.png", dpi=150)


def plot_example(output, nominal_rows, test_rows, test):
    choices = [(i, k) for i, learned in enumerate(test_rows) for k, row in enumerate(learned)
               if row["case"] == "upward" and row["joint_success"] and not nominal_rows[k]["joint_success"]]
    if not choices:
        choices = [(0, k) for k, row in enumerate(nominal_rows) if row["case"] == "upward"]
    i, k = choices[0]
    case = nominal_rows[k]
    training_seed = test[i]["training_seed"]
    fig = Figure(figsize=(9, 5), layout="constrained")
    fig.suptitle(f"Pulso ascendente · semilla {case['seed']} · réplica PPO {training_seed}")
    support_ax, error_ax = fig.subplots(2, 1, sharex=True)
    for folder, label, color in (("test-nominal", "Nominal", "#68768a"), (f"test-{training_seed}", "PPO A", "#0f766e")):
        with np.load(output / folder / "trajectories.npz") as trace:
            frames = trace["frame"][k]
            force = trace["outgoing_pulse_world_n"][k]
            support_ax.step(frames, trace["supporting_fingers"][k], where="mid", label=label, color=color)
            error_ax.plot(frames, trace["yaw_error_deg"][k], color=color)
    active = np.flatnonzero(np.any(force != 0, axis=1))
    for ax in (support_ax, error_ax):
        if active.size:
            ax.axvspan(active[0], active[-1] + 1, color="#8193ad", alpha=.17)
        ax.grid(alpha=.21)
    support_ax.legend(loc="upper right")
    support_ax.set_ylabel("Dedos en apoyo")
    error_ax.set(ylabel="Error de giro (°)", xlabel="Fotograma")
    fig.savefig(output / "test-example-by-frame.png", dpi=150)
    return {"seed": case["seed"], "case": case["case"], "training_seed": training_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/pause-regrasp-v2"))
    parser.add_argument("--output", type=Path, default=Path("runs/learn-turn-a-perturbed-v1"))
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT_S)
    parser.add_argument("--confirm-updates", type=int, choices=range(MIN_CONFIRM_UPDATES, MAX_CONFIRM_UPDATES + 1, 8),
                        help="Pin the confirmation action budget when reproducing a completed run.")
    args = parser.parse_args()
    if args.output.exists() or args.time_limit <= 0:
        parser.error("The output must be new and the time budget positive")
    frozen = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    drive = Drive(**frozen["drive"])
    pulses = {case: Pulse(**frozen["cases"][case]) for case in CASES}
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"environment": ENV_ID, "time_limit_s": args.time_limit, "time_scope": "training and validation; frozen test afterward",
                "split": {"train": TRAIN_SEEDS, "validation": VAL_SEEDS, "test": TEST_SEEDS}, "frozen": frozen,
                "initializations": INITIALIZATIONS, "initial_rewards": {"turn": TURN_REWARD, "balanced": BALANCED_REWARD},
                "screen_seed": SCREEN_SEED, "screen_updates": SCREEN_UPDATES, "confirm_seeds": REPLICATES,
                "max_confirm_updates": MAX_CONFIRM_UPDATES, "confirm_updates_override": args.confirm_updates,
                "actions_per_update": ACTIONS_PER_UPDATE,
                "versions": {name: version(name) for name in ("mujoco", "numpy", "torch", "gymnasium-robotics")}}
    write_json(args.output / "protocol.json", protocol)
    started = time.monotonic()
    deadline = started + args.time_limit
    baseline_val, _ = evaluate(drive, pulses, VAL_SEEDS, None, args.output / "validation-nominal", raw_traces=False)
    screen, confirm = [], {"fixed": [], "retuned": []}
    for initialization in INITIALIZATIONS:
        for name, weights in (("turn", TURN_REWARD), ("balanced", BALANCED_REWARD)):
            if time.monotonic() >= deadline:
                break
            screen.append(train_trial(args.output, f"screen-{initialization}-{name}", initialization, SCREEN_SEED,
                                      weights, SCREEN_UPDATES, drive, pulses, deadline))
    eligible = [trial for trial in screen if trial["status"] == "complete"]
    if not eligible:
        raise RuntimeError("Budget ended before any configuration completed validation")
    strongest = max(eligible, key=lambda trial: score(trial["validation"]))
    fixed = strongest["weights"]
    changed, reason = retune(fixed, baseline_val, strongest["validation"])
    per_update = max(t["training_seconds"] / SCREEN_UPDATES for t in eligible)
    val_cost = max(t["total_seconds"] - t["training_seconds"] for t in eligible)
    remaining = deadline - time.monotonic()
    affordable = int((remaining / 6 - val_cost - 5) / max(per_update, .01)) // 8 * 8
    confirm_updates = args.confirm_updates if args.confirm_updates is not None else min(MAX_CONFIRM_UPDATES, affordable)
    reassessment = {"screen_winner": strongest["name"], "fixed": fixed, "retuned": changed,
                    "based_on_nominal": baseline_val["disturbed"], "based_on_screen": strongest["validation"]["disturbed"],
                    "reason": reason, "confirmation_updates_per_replica": max(0, confirm_updates)}
    write_json(args.output / "retuning.json", reassessment)
    print(f"Frozen for confirmation: {strongest['initialization']}; {reason} Budget: {confirm_updates} updates per replica.", flush=True)
    if len(eligible) == 6 and confirm_updates >= MIN_CONFIRM_UPDATES:
        for seed in REPLICATES:
            if time.monotonic() + 2 * (confirm_updates * per_update + val_cost) >= deadline:
                break
            for name, weights in (("fixed", fixed), ("retuned", changed)):
                confirm[name].append(train_trial(args.output, f"confirm-{name}-{seed}", strongest["initialization"], seed,
                                                weights, confirm_updates, drive, pulses, deadline))
    usable = {key: {t["seed"]: t for t in trials if t["status"] == "complete"} for key, trials in confirm.items()}
    matched = sorted(set(usable["fixed"]) & set(usable["retuned"]))
    confirmation = {key: averaged_validation([table[s] for s in matched]) for key, table in usable.items()} if matched else {}
    chosen = max(confirmation, key=lambda key: score(confirmation[key])) if matched else "screen-only"
    finalists = [usable[chosen][seed] for seed in matched] if matched else [strongest]
    training_seconds = time.monotonic() - started
    selection = {"screen": screen, "confirmation_trials": confirm, "matched_confirmation_seeds": matched,
                 "confirmation_validation": confirmation, "selected_recipe": chosen,
                 "selected_trials": [trial["name"] for trial in finalists], "training_validation_seconds": training_seconds}
    write_json(args.output / "selection-before-test.json", selection)
    print(f"Test unlocked: {chosen}, {len(finalists)} frozen replicas after {training_seconds:.1f} s.", flush=True)

    nominal, nominal_rows = evaluate(drive, pulses, TEST_SEEDS, None, args.output / "test-nominal", raw_traces=True)
    test, test_rows = [], []
    for trial in finalists:
        actor = build_actor(trial["initialization"], trial["seed"])
        actor.load_state_dict(torch.load(args.output / trial["name"] / "policy.pt", weights_only=True))
        metrics, rows = evaluate(drive, pulses, TEST_SEEDS, actor, args.output / f"test-{trial['seed']}", raw_traces=True)
        test.append({"training_seed": trial["seed"], "selected_trial": trial["name"], "metrics": metrics})
        test_rows.append(rows)
    ramp, ramp_rows = evaluate_ramp(drive, pulses, args.output / "test-fixed-ramp")
    report = {**selection, "validation_nominal": baseline_val, "test_nominal": nominal, "test_replicates": test,
              "test_fixed_ramp": ramp, "paired_test": paired_test(nominal_rows, test_rows),
              "paired_test_vs_fixed_ramp": paired_test(ramp_rows, test_rows),
              "elapsed_seconds_including_test": time.monotonic() - started}
    report["example"] = plot_example(args.output, nominal_rows, test_rows, test)
    write_json(args.output / "summary.json", report)
    plot_results(args.output, nominal, finalists, test, ramp)
    plot_validation(args.output, report)
    print(f"Completed {len(eligible)} screening cells and {len(matched)} matched confirmations. Results: {args.output}")


if __name__ == "__main__":
    main()
