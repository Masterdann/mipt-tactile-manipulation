"""Validate the frozen tactile unloading gate with three physical rollouts per case."""

import argparse
import csv
import gzip
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from matplotlib.figure import Figure

from run_alarm_intervention import (
    ACTUATORS, BOOTSTRAP_REPS, BOOTSTRAP_SEED, DIRECTION, ENV_ID, FIXED_THRESHOLD,
    FRAME_FIELDS, FRICTIONS, METRICS, PROFILES, STEP_S, STEPS, TACTILE_HISTORY,
    DoseController, Drive, Pulse, confirmed_drop_frames, controller_from, evaluation_start,
    features_at_alarm, log_trial, matched_reset, read_json, run_episode, sensor_groups,
    tactile_unloading, verify_archive, verify_pair, write_json, write_rows,
)

SEEDS = tuple(range(5400, 5592))
SMOKE_SEEDS = (5398, 5399)
ARMS = {"continue": "feedback", "intervene": "regrasp", "selective": "feedback"}
UNLOADING_THRESHOLD = .25
CONTRASTS = (("selective", "intervene"), ("selective", "continue"), ("intervene", "continue"))


class SelectiveDoseController(DoseController):
    unloading_at_alarm = None
    gate_features = None

    def should_intervene(self, history):
        return self.unloading_at_alarm >= UNLOADING_THRESHOLD

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        score, alarm = super().alarm_decision(gate, speed, tactile, peaks, yaw, position)
        if alarm:
            assert self.method == "feedback" and self.unloading_at_alarm is None
            history = np.asarray(self.peaks_trace[-TACTILE_HISTORY - 1:])
            assert len(history) == TACTILE_HISTORY + 1
            self.unloading_at_alarm = float(tactile_unloading(history[-1], np.median(history[:-1], axis=0)))
            if self.should_intervene(history):
                self.method = "regrasp"
        return score, alarm


def verify_selected(selective, reference):
    run, agent, yaw = selective
    expected, other, expected_yaw = reference
    for name in ("time", "states", "poses", "contact_forces", "actions", "applied_force"):
        np.testing.assert_array_equal(getattr(run, name), getattr(expected, name), err_msg=name)
    for name in vars(run.motion):
        np.testing.assert_array_equal(getattr(run.motion, name), getattr(expected.motion, name), err_msg=name)
    for name in (
        "scores", "gates", "alarms", "counts", "peaks_trace", "velocity_changes", "modes",
        "nominal", "progress_trace", "auxiliary_trace", "selected_trace", "turn_trace", "scales",
        "closures", "verified_support_trace", "guard_trace",
    ):
        np.testing.assert_array_equal(getattr(agent, name), getattr(other, name), err_msg=name)
    assert run.end_flags == expected.end_flags
    for name in ("pause_frame", "resume_frame", "timeout_frame", "completion_frame"):
        assert getattr(agent, name) == getattr(other, name), name
    np.testing.assert_array_equal(yaw, expected_yaw)
    np.testing.assert_array_equal(confirmed_drop_frames(run), confirmed_drop_frames(expected))


def upper_binomial_95(events, trials):
    if events == trials:
        return 1.
    lower, upper = 0., 1.
    for _ in range(53):
        probability = (lower + upper) / 2
        tail = sum(comb(trials, k) * probability**k * (1 - probability)**(trials - k)
                   for k in range(events + 1))
        if tail > .05:
            lower = probability
        else:
            upper = probability
    return upper


def summarize_subset(rows, seeds, sample):
    def total(key):
        return sum(row[key] for row in rows)

    harmful = sorted({row["seed"] for row in rows if row["new_drop_vs_intervene"]})
    drops = {arm: total(f"dropped_{arm}") for arm in ARMS}
    alarmed = sum(row["first_alarm_frame"] is not None for row in rows)
    omitted = total("maneuver_omitted")
    summary = {
        "pairs": len(rows), "seeds": len({row["seed"] for row in rows}), "alarms": alarmed,
        "maneuvers": {arm: total(f"maneuver_{arm}") for arm in ARMS},
        "maneuvers_omitted": omitted, "fraction_omitted_of_alarm_maneuvers": omitted / alarmed if alarmed else None,
        "drops": drops, "new_drops_vs_intervene": total("new_drop_vs_intervene"),
        "drops_avoided_vs_intervene": total("drop_avoided_vs_intervene"),
        "rescues_lost": total("rescue_lost"), "rescues_retained": total("rescue_retained"),
        "rescues_available": total("rescue_available"),
        "selective_drops_avoided_vs_continue": total("selective_drop_avoided_vs_continue"),
        "selective_new_drops_vs_continue": total("selective_new_drop_vs_continue"),
        "harmful_seed_count": len(harmful), "harmful_seeds": harmful,
        "upper_one_sided_95_harm_seed": upper_binomial_95(len(harmful), len(seeds)),
        "metrics": {},
    }
    seed_index = {seed: i for i, seed in enumerate(seeds)}
    clusters = [seed_index[row["seed"]] for row in rows]
    alarm_counts = np.bincount(clusters, weights=[row["first_alarm_frame"] is not None for row in rows],
                               minlength=len(seeds))[sample].sum(axis=1)
    omitted_counts = np.bincount(clusters, weights=[row["maneuver_omitted"] for row in rows],
                                 minlength=len(seeds))[sample].sum(axis=1)
    valid_alarms = alarm_counts > 0
    summary["fraction_omitted_ci_95"] = (
        np.quantile(omitted_counts[valid_alarms] / alarm_counts[valid_alarms], [.025, .975]).tolist()
        if valid_alarms.any() else None
    )
    for metric in METRICS:
        present = [row for row in rows if all(row[f"{metric}_{arm}"] is not None for arm in ARMS)]
        n = len(present)
        if not n:
            summary["metrics"][metric] = {"n": 0}
            continue
        clusters = np.array([seed_index[row["seed"]] for row in present])
        counts = np.bincount(clusters, minlength=len(seeds))[sample].sum(axis=1)
        valid = counts > 0
        values = {arm: np.array([row[f"{metric}_{arm}"] for row in present], dtype=float) for arm in ARMS}
        outcome = {"n": n, "mean": {arm: float(values[arm].mean()) for arm in ARMS}}
        for test, ref in CONTRASTS:
            delta = values[test] - values[ref]
            sums = np.bincount(clusters, weights=delta, minlength=len(seeds))[sample].sum(axis=1)
            outcome[f"{test}_minus_{ref}"] = {
                "delta": float(delta.mean()), "ci_95": np.quantile(sums[valid] / counts[valid], [.025, .975]).tolist(),
            }
        summary["metrics"][metric] = outcome
    return summary


def make_pair(rows, features, alarm, chosen):
    first = rows["continue"]
    row = {key: first[key] for key in ("seed", "friction", "condition", "pulse_start_action", "first_alarm_frame")}
    start = first["pulse_start_action"]
    row.update(alarm_phase=None if alarm is None else "pre" if alarm < start else "at" if alarm == start else "post",
               selected_arm=chosen, **features)
    for arm, episode in rows.items():
        row[f"maneuver_{arm}"] = episode["pause_frame"] is not None
        row.update({f"{metric}_{arm}": episode[metric] for metric in METRICS})
    cont, always, select = (row[f"dropped_{arm}"] for arm in ARMS)
    available = cont and not always
    row.update(
        maneuver_omitted=row["maneuver_intervene"] and not row["maneuver_selective"],
        new_drop_vs_intervene=select and not always, drop_avoided_vs_intervene=always and not select,
        rescue_available=available, rescue_lost=available and select, rescue_retained=available and not select,
        selective_drop_avoided_vs_continue=cont and not select, selective_new_drop_vs_continue=select and not cont,
    )
    return row


def plot(output, summary):
    fig = Figure(figsize=(10, 4), layout="constrained")
    drops, decisions = fig.subplots(1, 2)
    x = np.arange(len(PROFILES))
    labels = ("Sin pulso", "Subida brusca", "Rampa")
    cases = summary["by_condition"].values()
    for i, (arm, label, color) in enumerate(zip(
        ARMS, ("Continuar", "Intervenir siempre", "Intervención selectiva"), ("#64748b", "#2563eb", "#0f766e"),
    )):
        bars = drops.bar(x + (i - 1) * .24, [item["drops"][arm] for item in cases], width=.22,
                         label=label, color=color)
        drops.bar_label(bars)
    for shift, (metric, label, color) in zip((-.24, 0, .24), (
        ("maneuvers_omitted", "Maniobras omitidas", "#64748b"),
        ("rescues_retained", "Rescates retenidos", "#0f766e"),
        ("rescues_lost", "Rescates perdidos", "#b45309"),
    )):
        bars = decisions.bar(x + shift, [item[metric] for item in cases], width=.22, label=label, color=color)
        decisions.bar_label(bars)
    for ax, title in ((drops, "Caídas por brazo"), (decisions, "Efecto de la selección")):
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.set_ylabel("Episodios emparejados")
        ax.margins(y=.32)
        ax.legend()
    fig.savefig(output / "selective-alarm-validation.png", dpi=160)


def choose_unloading(episode, alarm):
    features = features_at_alarm(episode, alarm)
    ratio = features["unloading_ratio"]
    return ("intervene" if ratio is not None and ratio >= UNLOADING_THRESHOLD else "continue"), {}


def evaluate_friction(output, source, prior, seeds, coefficient, *, selective_class, choose):
    gym.register_envs(gymnasium_robotics)
    pairs, episodes = [], []
    audit = dict(matched_triplets=0, exact_selective_continue=0, exact_selective_intervene=0,
                 exact_no_alarm_triplets=0, archived_replay=None)
    drive = Drive(**prior["drive"])
    controller = controller_from(prior)
    selective_controller = partial(selective_class, **controller.keywords)
    initial_states = {}
    shard = output / f"frames-mu-{coefficient:.2f}.csv.gz"
    with gzip.open(shard, "wt", encoding="utf-8", newline="", compresslevel=3) as file:
        writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
        if coefficient == FRICTIONS[0]:
            writer.writeheader()
        folder = output / f"mu-{coefficient:.2f}"
        (folder / "traces").mkdir(parents=True)
        env = gym.make(ENV_ID)
        try:
            raw = env.unwrapped
            groups = sensor_groups(raw)
            actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
            reset = matched_reset(raw.model, coefficient)
            hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)

            def execute(seed, arm, pulse, profile=None):
                factory = selective_controller if arm == "selective" else controller
                return run_episode(env, seed, hold, ARMS[arm], drive, groups, actuators,
                                   evaluation_start(seed), pulse, controller=factory, reset_scene=reset,
                                   pulse_profile_n=profile)

            if coefficient == .65:
                audit["archived_replay"] = verify_archive(execute, source, prior)
            for index, seed in enumerate(seeds, 1):
                start = evaluation_start(seed)
                for case, profile in PROFILES.items():
                    pulse = Pulse(DIRECTION, 0., len(profile))
                    trials = {arm: execute(seed, arm, pulse, profile) for arm in ARMS}
                    force = np.zeros(STEPS)
                    force[start:start + len(profile)] = profile
                    first, second, selective = trials.values()
                    alarm = verify_pair(first, second, force)
                    features = features_at_alarm(first, alarm)
                    ratio = features["unloading_ratio"]
                    assert selective[1].unloading_at_alarm == ratio
                    chosen, gate_features = choose(first, alarm)
                    if selective[1].gate_features is not None:
                        assert selective[1].gate_features == gate_features
                    features.update(gate_features)
                    verify_selected(selective, trials[chosen])
                    if alarm is None:
                        verify_selected(first, second)
                    observation = first[0].states[0]
                    np.testing.assert_array_equal(observation, initial_states.setdefault(seed, observation.copy()))
                    audit["matched_triplets"] += 1
                    audit[f"exact_selective_{chosen}"] += 1
                    audit["exact_no_alarm_triplets"] += int(alarm is None)
                    rows = {
                        arm: log_trial(folder, writer, seed, coefficient, case, arm, pulse, trial, alarm)
                        for arm, trial in trials.items()
                    }
                    for arm, trial in trials.items():
                        assert bool(confirmed_drop_frames(trial[0])[-1]) == rows[arm]["dropped"]
                    episodes.extend({**row, **features, "selective_chosen_arm": chosen} for row in rows.values())
                    pair = make_pair(rows, features, alarm, chosen)
                    pair.update({f"trace_{arm}": row["trace"] for arm, row in rows.items()})
                    pairs.append(pair)
                if index % 16 == 0 or index == len(seeds):
                    print(f"μ={coefficient:.2f} · {index}/{len(seeds)} seeds", flush=True)
        finally:
            env.close()
    return pairs, episodes, audit, initial_states, shard


def evaluate(output, source, prior, seeds, workers, *, selective_class=SelectiveDoseController,
             choose=choose_unloading):
    job = partial(evaluate_friction, output, source, prior, seeds, selective_class=selective_class, choose=choose)
    if workers == 1:
        results = [job(coefficient) for coefficient in FRICTIONS]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(job, FRICTIONS))
    pairs, episodes = [], []
    audit = {"identical_cross_friction_initial_observations": 0}
    references = results[0][3]
    # Concatenated gzip members decompress as one CSV. Only the first has a header.
    with (output / "frames.csv.gz").open("wb") as file:
        for friction_pairs, friction_episodes, checked, observations, shard in results:
            pairs.extend(friction_pairs)
            episodes.extend(friction_episodes)
            for key, value in checked.items():
                if key == "archived_replay":
                    audit[key] = value or audit.get(key)
                else:
                    audit[key] = audit.get(key, 0) + value
            for seed in seeds:
                np.testing.assert_array_equal(observations[seed], references[seed])
                audit["identical_cross_friction_initial_observations"] += 1
            with shard.open("rb") as source_file:
                shutil.copyfileobj(source_file, file)
            shard.unlink()
    write_rows(output / "episodes.csv", episodes)
    write_rows(output / "pairs.csv", pairs)
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(seeds), size=(BOOTSTRAP_REPS, len(seeds)))
    summarize = partial(summarize_subset, seeds=seeds, sample=sample)
    perturbed = [row for row in pairs if row["condition"] != "control"]
    summary = {
        "audit": audit, "overall": summarize(pairs), "primary_perturbed": summarize(perturbed),
        "by_condition": {case: summarize([row for row in pairs if row["condition"] == case]) for case in PROFILES},
        "perturbed_by_friction": {
            f"{mu:.2f}": summarize([row for row in perturbed if row["friction"] == mu]) for mu in FRICTIONS
        },
        "by_condition_friction": {
            case: {f"{mu:.2f}": summarize([row for row in pairs if row["condition"] == case and row["friction"] == mu])
                   for mu in FRICTIONS}
            for case in PROFILES
        },
    }
    write_json(output / "summary.json", summary)
    plot(output, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/selective-alarm-validation-v1"))
    parser.add_argument("--smoke", action="store_true", help="Run out-of-cohort seeds with temporary output")
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    args = parser.parse_args()
    prior = read_json(args.source / "protocol.json")
    gym.register_envs(gymnasium_robotics)
    if args.smoke:
        with TemporaryDirectory(prefix="selective-alarm-smoke-") as sample:
            report = evaluate(Path(sample), args.source, prior, SMOKE_SEEDS, args.workers)
            print(f"Smoke passed: {report['audit']}", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "environment": ENV_ID, "source": str(args.source), "seeds": SEEDS, "frictions": FRICTIONS, "arms": ARMS,
        "drive": prior["drive"], "shared_correction": prior["shared_correction"], "filter": prior["filter"],
        "routes": prior["routes"], "fixed_alarm_threshold_m_s": FIXED_THRESHOLD,
        "maneuver": {key: prior[key] for key in ("burst_normalized", "standard_burst_frames",
                                                 "minimum_frames_between_starts")},
        "require_companion": True, "pulse_profiles_n": PROFILES, "pulse_direction_world": DIRECTION,
        "pulse_start": "evaluation_start(seed), only passed to the environment rollout",
        "selection": {"threshold": UNLOADING_THRESHOLD, "prior_frames": TACTILE_HISTORY,
                      "rule": "At the shared first alarm only, choose regrasp if unloading >= threshold"},
        "step_s": STEP_S, "terminal_frame": STEPS,
        "drop": "First depth breach sustained for the frozen consecutive-frame criterion",
        "bootstrap": {"unit": "seed, retaining all friction and scenario rows", "reps": BOOTSTRAP_REPS,
                      "seed": BOOTSTRAP_SEED, "confidence": .95},
    })
    evaluate(args.output, args.source, prior, SEEDS, args.workers)
    print(f"Completed matched selective alarm validation: {args.output}", flush=True)


if __name__ == "__main__":
    main()
