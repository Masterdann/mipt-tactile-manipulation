"""Evaluate frozen A/B/C policies under held-out cube sliding friction."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure

from record_rollout import ENV_ID
from run_pause_regrasp import CASES, Drive, Pulse
from train_tactile_abc import VARIANTS, HistoryTask, build_actor, forecast_ap
from tune_turning_a import evaluate, evaluate_ramp, paired_test, write_json


ROBUSTNESS_SEEDS = tuple(range(2100, 2124))
COEFFICIENTS = (.65, 1., 1.35)
PROBE_SEEDS = (1980, 1987)


def set_cube_friction(model, coefficient):
    cube = model.geom("object").id
    mate = ((model.geom_contype[cube] & model.geom_conaffinity) != 0) | (
        (model.geom_conaffinity[cube] & model.geom_contype) != 0
    )
    mate[cube] = False
    if coefficient <= 0 or not mate.any() or np.any((model.pair_geom1 == cube) | (model.pair_geom2 == cube)):
        raise ValueError("The cube must use dynamically generated contacts and positive sliding friction")
    if np.any(model.geom_priority[mate] != model.geom_priority[cube]) or np.any(model.geom_condim[mate] > model.geom_condim[cube]):
        raise ValueError("Raising the cube priority would change the existing contact dimensions or priority")
    for field in ("geom_solref", "geom_solimp", "geom_friction"):
        values = getattr(model, field)
        if field == "geom_friction":
            if model.geom_condim[cube] > 4:
                raise ValueError("Rolling friction is active in this model")
            values = values[:, :2]
        np.testing.assert_array_equal(values[mate], np.broadcast_to(values[cube], values[mate].shape))
    model.geom_priority[cube] += 1
    model.geom_friction[cube, 0] = coefficient


def matched_reset(model, coefficient):
    """Draw the same nominal reset state, then apply reserved friction before acting."""
    cube = model.geom("object").id
    priority = int(model.geom_priority[cube])
    nominal_friction = model.geom_friction[cube].copy()
    set_cube_friction(model, coefficient)
    held_priority = int(model.geom_priority[cube])
    held_friction = model.geom_friction[cube].copy()

    def reset_scene(env, seed):
        model.geom_priority[cube] = priority
        model.geom_friction[cube] = nominal_friction
        try:
            return env.reset(seed=seed)
        finally:
            model.geom_priority[cube] = held_priority
            model.geom_friction[cube] = held_friction

    return reset_scene


def configuration_audit():
    env = gym.make(ENV_ID)
    raw = env.unwrapped
    model = raw.model
    contact_counts = {}
    initial = {}
    try:
        cube = model.geom("object").id
        priority, friction = int(model.geom_priority[cube]), model.geom_friction[cube].copy()
        for coefficient in COEFFICIENTS:
            model.geom_priority[cube] = priority
            model.geom_friction[cube] = friction
            reset_scene = matched_reset(model, coefficient)
            contacts = 0
            for seed in PROBE_SEEDS:
                state, _ = reset_scene(env, seed)
                if seed in initial:
                    np.testing.assert_array_equal(state["observation"], initial[seed])
                else:
                    initial[seed] = state["observation"].copy()
                for _ in range(6):
                    env.step(np.zeros(env.action_space.shape, dtype=env.action_space.dtype))
                    for contact in raw.data.contact:
                        if cube in contact.geom:
                            np.testing.assert_allclose(contact.friction[:2], coefficient, rtol=0, atol=1e-10)
                            np.testing.assert_allclose(contact.friction[2:], friction[[1, 2, 2]], rtol=0, atol=1e-10)
                            contacts += 1
            if not contacts:
                raise RuntimeError("The friction audit needs observed cube contacts")
            contact_counts[str(coefficient)] = contacts
    finally:
        env.close()
    return contact_counts


def unit_trace_audit(drive, pulses, weights):
    original = HistoryTask(drive, pulses, weights, tactile=True)
    equivalent = HistoryTask(drive, pulses, weights, tactile=True)
    try:
        reset_scene = matched_reset(equivalent.model, 1.)
        residual = np.zeros(len(original.control_indices), dtype=np.float32)
        for seed in PROBE_SEEDS:
            for case in CASES:
                original.reset(seed, case=case, record=True)
                equivalent.reset(seed, case=case, record=True, reset_scene=reset_scene)
                done = False
                while not done:
                    _, _, done, _ = original.step(residual)
                    equivalent.step(residual)
                second = equivalent.arrays()
                for key, array in original.arrays().items():
                    np.testing.assert_allclose(array, second[key], rtol=0, atol=1e-10, equal_nan=True)
    finally:
        original.close()
        equivalent.close()
    return len(PROBE_SEEDS) * len(CASES)


def plot_results(output, report):
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    points = np.arange(len(COEFFICIENTS))
    labels = [str(x) for x in COEFFICIENTS]
    for name, label, color in (("nominal", "Nominal", "#65768a"), ("fixed_ramp", "Rampa fija", "#867396"),
                               ("A", "A", "#b26833"), ("B", "B", "#367093"), ("C", "C", "#0f766e")):
        values = []
        for key in labels:
            entry = report["coefficients"][key]
            if name in VARIANTS:
                values.append(np.mean([row["metrics"]["disturbed"]["joint"] for row in entry["test"][name]]))
            else:
                values.append(entry[name]["disturbed"]["joint"])
        ax.plot(points, values, marker="o", color=color, label=label)
    ax.set(title="Recuperación y giro con fricción reservada", xlabel="Coeficiente de fricción deslizante del cubo",
           ylabel="Éxitos conjuntos sobre 72 ensayos con pulso", xticks=points, xticklabels=labels)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.22)
    ax.legend(ncol=3, fontsize=9)
    fig.savefig(output / "friction-joint-success.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/tactile-abc-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/tactile-friction-v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output must be a new directory")
    source = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.previous / "frozen-before-test.json").read_text(encoding="utf-8"))
    if {s for split in source["scenario_seed_split"].values() for s in split}.intersection(ROBUSTNESS_SEEDS):
        raise ValueError("Friction evaluation must use fresh scenario seeds")
    drive = Drive(**source["drive"])
    pulses = {case: Pulse(**source["pulse_config"][case]) for case in CASES}
    weights = source["weights"]
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    protocol = {"source": str(args.previous), "scenario_seeds": ROBUSTNESS_SEEDS, "coefficients": COEFFICIENTS,
                "actual_contacts_checked": configuration_audit(), "unit_traces_checked": unit_trace_audit(drive, pulses, weights),
                "frozen_training_seeds": source["training_random_seeds"], "checkpoint_rule": frozen["checkpoint_rule"]}
    write_json(args.output / "protocol.json", protocol)
    print("Verified actual sliding coefficients and eight nominal-equivalence traces.", flush=True)
    results = {}
    for coefficient in COEFFICIENTS:
        folder = args.output / f"mu-{coefficient:.2f}"
        folder.mkdir()
        change = partial(matched_reset, coefficient=coefficient)
        nominal, nominal_rows = evaluate(drive, pulses, ROBUSTNESS_SEEDS, None, folder / "nominal", raw_traces=True,
                                         reward_weights=weights, configure_reset=change)
        ramp, ramp_rows = evaluate_ramp(drive, pulses, folder / "fixed-ramp", seeds=ROBUSTNESS_SEEDS, configure_reset=change)
        test, test_rows = ({key: [] for key in VARIANTS} for _ in range(2))
        for trial in frozen["trials"]:
            variant, seed = trial["variant"], trial["training_seed"]
            key = f"{variant}-{seed}"
            actor = build_actor(seed)
            actor.load_state_dict(torch.load(args.previous / key / "policy.pt", weights_only=True))
            metrics, rows = evaluate(drive, pulses, ROBUSTNESS_SEEDS, actor, folder / key, raw_traces=True,
                                     task_type=partial(HistoryTask, tactile=variant != "A"), reward_weights=weights,
                                     configure_reset=change, include_forecast=variant == "C")
            forecast = forecast_ap(folder / key / "trajectories.npz") if variant == "C" else None
            test[variant].append({"seed": seed, "metrics": metrics, "forecast": forecast})
            test_rows[variant].append(rows)
        results[str(coefficient)] = {"nominal": nominal, "fixed_ramp": ramp, "test": test,
                                     "paired": {"B_minus_A": paired_test(nominal_rows, test_rows["B"], base_runs=test_rows["A"]),
                                                "C_minus_B": paired_test(nominal_rows, test_rows["C"], base_runs=test_rows["B"]),
                                                **{f"{v}_minus_ramp": paired_test(ramp_rows, test_rows[v]) for v in VARIANTS}}}
        write_json(folder / "summary.json", results[str(coefficient)])
        print(f"Completed cube sliding friction {coefficient:.2f}", flush=True)
    report = {"protocol": protocol, "coefficients": results, "evaluation_seconds": time.monotonic() - started}
    write_json(args.output / "summary.json", report)
    plot_results(args.output, report)
    print(f"All friction levels complete: {args.output.resolve()}")


if __name__ == "__main__":
    main()
