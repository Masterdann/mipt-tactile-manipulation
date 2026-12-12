"""Validate cube-related tactile support and test it in the post-ramp selector."""

import argparse
import csv
import gzip
import json
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

from collect_offline import sensor_groups
from evaluate_reserved_friction import matched_reset
from record_rollout import ENV_ID, PULSE_START_STEP, SUPPORT_THRESHOLD_N, assert_replay, assert_shared_prefix
from run_closed_loop import FRAME_COLUMNS, TARGET_TOLERANCE_DEG
from run_contact_yaw import ADAPTIVE, CONTACT_COLUMNS, ContactYawController, aggregate_selection, record
from run_grasp_verification import FRAME_EXTRAS
from run_grip_comparison import FRAME_FIELDS
from run_pause_regrasp import ACTUATORS, CASES, EXTRA_COLUMNS, STEPS, Drive, Pulse, run_episode, write_rows
from run_recovery_lead import bootstrap_effect
from run_yaw_authority import AUTHORITY_COLUMNS, BASELINE, key, verify_pair
from tune_turning_a import evaluation_start, write_json


SEEDS = tuple(range(3700, 3748))
DEVELOPMENT_SEEDS = tuple(range(3500, 3548, 2))
FILTERED = "geometry_tactile"
METHODS = (BASELINE, ADAPTIVE, FILTERED)
APPROXIMATIONS = ("center", "extent")
MARGIN_GRID_MM = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 28, 36)
MIN_DEVELOPMENT_RECALL = .5
RING_INDEX = tuple(ACTUATORS).index("rf")
GEOMETRY_COLUMNS = (
    *(f"{digit}_nearest_site_m" for digit in ACTUATORS),
    *(f"{digit}_nearest_loaded_site_m" for digit in ACTUATORS),
    *(f"{digit}_cube_support_filtered" for digit in ACTUATORS),
)


class CubeProximity:
    def __init__(self, raw, groups):
        self.model, self.data = raw.model, raw.data
        self.cube = self.model.geom("object").id
        if self.model.geom_type[self.cube] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("The support estimator expects a box-shaped cube")
        self.half = self.model.geom_size[self.cube].copy()
        channels = [groups[digit] for digit in ACTUATORS]
        self.indices = np.concatenate(channels)
        self.starts = np.cumsum([0, *(len(group) for group in channels[:-1])])
        self.sites = self.model.sensor_objid[raw._touch_sensor_id][self.indices]
        self.sizes = self.model.site_size[self.sites]
        site_type = self.model.site_type[self.sites]
        self.box = site_type == mujoco.mjtGeom.mjGEOM_BOX
        self.sphere = site_type == mujoco.mjtGeom.mjGEOM_SPHERE
        if not (self.box | self.sphere).all():
            raise ValueError("Unsupported tactile site geometry")
        self.box_ids = self.sites[self.box]
        self.box_sizes = self.sizes[self.box]

    def measure(self, tactile, approximations):
        world_from_cube = self.data.geom_xmat[self.cube].reshape(3, 3)
        centers = (self.data.site_xpos[self.sites] - self.data.geom_xpos[self.cube]) @ world_from_cube
        face_gap = np.abs(centers) - self.half
        center_distance = np.linalg.norm(np.maximum(face_gap, 0), axis=-1)
        distances = {"center": center_distance}
        if "extent" in approximations:
            box_orientations = self.data.site_xmat[self.box_ids].reshape(-1, 3, 3)
            cube_from_site = world_from_cube.T @ box_orientations
            half_extent = np.einsum("nik,nk->ni", np.abs(cube_from_site), self.box_sizes)
            distance = np.empty_like(center_distance)
            distance[self.box] = np.linalg.norm(np.maximum(face_gap[self.box] - half_extent, 0), axis=-1)
            distance[self.sphere] = np.maximum(center_distance[self.sphere] - self.sizes[self.sphere, 0], 0)
            distances["extent"] = distance
        loaded = tactile[self.indices] >= SUPPORT_THRESHOLD_N
        return {name: (np.minimum.reduceat(distances[name], self.starts),
                       np.minimum.reduceat(np.where(loaded, distances[name], np.inf), self.starts))
                for name in approximations}


class GeometryYawController(ContactYawController):
    def __init__(self, raw, method, drive, groups, actuators, *, approximations, margin, **kwargs):
        super().__init__(raw, method, drive, groups, actuators, **kwargs)
        self.proximity = CubeProximity(raw, groups)
        self.approximations, self.margin = tuple(approximations), margin
        self.distances = {name: [] for name in approximations}
        self.latest_loaded_distances = None

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        measured = self.proximity.measure(tactile, self.approximations)
        for name, pair in measured.items():
            self.distances[name].append(pair)
        self.latest_loaded_distances = measured[self.approximations[0]][1]
        return super().alarm_decision(gate, speed, tactile, peaks, yaw, position)

    def candidate_supported(self, index, current, median):
        supported = super().candidate_supported(index, current, median)
        return supported and (self.margin is None or self.latest_loaded_distances[index] <= self.margin)


def executor(env, coefficient, pulse_config, drive, threshold, *, controller_type=GeometryYawController):
    raw = env.unwrapped
    groups = sensor_groups(raw)
    actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
    hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
    reset_scene = matched_reset(raw.model, coefficient)

    def execute(seed, case, **settings):
        controller = partial(controller_type, threshold=threshold, **settings)
        return run_episode(env, seed, hold, "regrasp", drive, groups, actuators, evaluation_start(seed),
                           pulse_config[case], controller=controller, reset_scene=reset_scene)

    return execute


def signals(episode, approximations):
    run, agent, _ = episode
    return {
        "truth": run.contact_forces[:-1, :len(ACTUATORS)] >= SUPPORT_THRESHOLD_N,
        "tactile": np.array(agent.peaks_trace) >= SUPPORT_THRESHOLD_N,
        "post_ramp_excess": np.array(agent.post_ramp) & (np.array(agent.excess_trace) > TARGET_TOLERANCE_DEG),
        **{name: np.asarray(agent.distances[name]) for name in approximations},
    }


def concatenate(trials):
    return {name: np.concatenate([trial[name] for trial in trials]) for name in trials[0]}


def collect_development(source, output, protocol, choices, pulses, drive):
    measurements = []
    replay_count = 0
    for coefficient in protocol["coefficients"]:
        folder = source / f"mu-{coefficient:.2f}"
        with (folder / "episodes.csv").open(newline="", encoding="utf-8") as file:
            table = {(int(row["seed"]), row["condition"]): row for row in csv.DictReader(file) if row["method"] == ADAPTIVE}
        env = gym.make(ENV_ID)
        try:
            execute = executor(env, coefficient, pulses, drive, protocol["detector_threshold_m_s"])
            for seed in DEVELOPMENT_SEEDS:
                for case in CASES:
                    episode = execute(seed, case, authority=ADAPTIVE, choices=choices, approximations=APPROXIMATIONS, margin=None)
                    run, agent, _ = episode
                    with np.load(folder / table[seed, case]["trace"]) as archived:
                        np.testing.assert_array_equal(run.states, archived["observation"])
                        np.testing.assert_array_equal(run.actions, archived["executed_action"])
                        np.testing.assert_array_equal(agent.selected_trace, archived["selected_finger"][:-1])
                    sample = signals(episode, APPROXIMATIONS)
                    measurements.append({**sample, "seed": np.full(STEPS, seed),
                                         "case": np.full(STEPS, case), "frame": np.arange(STEPS),
                                         "coefficient": np.full(STEPS, coefficient)})
                    replay_count += 1
        finally:
            env.close()
    data = concatenate(measurements)
    np.savez_compressed(output / "development-measurements.npz", **data)
    return data, replay_count


def classification(truth, predicted):
    tp = int(np.count_nonzero(truth & predicted))
    fp = int(np.count_nonzero(~truth & predicted))
    fn = int(np.count_nonzero(truth & ~predicted))
    tn = int(np.count_nonzero(~truth & ~predicted))
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f_score = 1.25 * precision * recall / (.25 * precision + recall) if .25 * precision + recall else 0.
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
            "precision": precision, "recall": recall, "f0_5": f_score}


def fit_filter(data):
    mask = data["post_ramp_excess"]
    truth = data["truth"][mask, RING_INDEX]
    if not truth.any():
        raise ValueError("Development needs annular support events after the ramp")
    grid = []
    for name in APPROXIMATIONS:
        loaded = data[name][mask, 1, RING_INDEX]
        for margin_mm in MARGIN_GRID_MM:
            report = classification(truth, loaded <= margin_mm / 1000)
            grid.append({"approximation": name, "margin_mm": margin_mm, **report})
    feasible = [row for row in grid if row["recall"] >= MIN_DEVELOPMENT_RECALL]
    best = max(feasible or grid, key=lambda row: (row["f0_5"], row["precision"], row["recall"], -row["margin_mm"]))
    return {"selected": best, "minimum_recall_met": bool(feasible), "grid": grid,
            "tactile_on_selection_window": classification(truth, data["tactile"][mask, RING_INDEX])}


def evaluate_support(data, name, margin):
    near, loaded = data[name][:, 0, :], data[name][:, 1, :]
    estimators = {"tactile": data["tactile"], "geometry": near <= margin, "tactile_and_geometry": loaded <= margin}
    after = data["post_ramp_excess"]
    all_frames = data["frame"] >= PULSE_START_STEP
    scopes = {
        "all_fingers_from_turn_start": (all_frames, slice(None)),
        "all_fingers_after_ramp_with_excess": (after, slice(None)),
        "ring_after_ramp_with_excess": (after, RING_INDEX),
        "ring_after_outward_with_excess": (after & (data["case"] == "outward"), RING_INDEX),
    }
    return {label: {name: classification(data["truth"][mask, digits], values[mask, digits])
                     for name, values in estimators.items()} for label, (mask, digits) in scopes.items()}


def store_trial(output, writer, seed, case, name, start, pulse, episode, approximation, margin, *, extra_signals=None):
    run, agent, _ = episode
    measured = np.asarray(agent.distances[approximation])
    for frame, digit in enumerate(agent.selected_trace):
        if digit and name == FILTERED:
            assert measured[frame, 1, tuple(ACTUATORS).index(digit)] <= margin
    vectors = (
        *[np.r_[column, np.nan] for column in measured[:, 0, :].T],
        *[np.r_[column, np.nan] for column in measured[:, 1, :].T],
        *[np.r_[column <= margin, False] for column in measured[:, 1, :].T],
    )
    extras = dict(zip(GEOMETRY_COLUMNS, vectors))
    if extra_signals:
        extras.update(extra_signals)
    return record(output, writer, seed, case, name, start, pulse, episode, extra_signals=extras)


def run_coefficient(output, coefficient, *, common, initial_states, previous):
    output.mkdir()
    (output / "traces").mkdir()
    env = gym.make(ENV_ID)
    rows, offline = [], []
    prefixes = duplicates = replays = archival = 0
    pulses, drive, threshold, routes, approximation, margin = common
    settings = {
        BASELINE: {"choices": {}, "margin": None},
        ADAPTIVE: {"choices": routes, "margin": None},
        FILTERED: {"choices": routes, "margin": margin},
    }
    try:
        execute = executor(env, coefficient, pulses, drive, threshold)
        if coefficient == 1.35:
            trial = execute(3544, "outward", authority=ADAPTIVE, approximations=(approximation,), **settings[ADAPTIVE])
            run, agent, _ = trial
            with np.load(previous / "mu-1.35/traces/3544-outward-tactile_selected.npz") as archived:
                np.testing.assert_array_equal(run.states, archived["observation"])
                np.testing.assert_array_equal(run.actions, archived["executed_action"])
                np.testing.assert_array_equal(agent.selected_trace, archived["selected_finger"][:-1])
            archival += 1
        with gzip.open(output / "frames.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*FRAME_COLUMNS, *EXTRA_COLUMNS, *FRAME_EXTRAS, *FRAME_FIELDS,
                                                    *AUTHORITY_COLUMNS, *CONTACT_COLUMNS, *GEOMETRY_COLUMNS])
            writer.writeheader()
            for index, seed in enumerate(SEEDS, start=1):
                start, control = evaluation_start(seed), {}
                for case in CASES:
                    trials = {name: execute(seed, case, authority=name, approximations=(approximation,), **config)
                              for name, config in settings.items()}
                    duplicates += verify_pair(trials[BASELINE], trials[ADAPTIVE])
                    duplicates += verify_pair(trials[BASELINE], trials[FILTERED])
                    duplicates += verify_pair(trials[ADAPTIVE], trials[FILTERED])
                    prefixes += 3
                    for name, episode in trials.items():
                        run, agent, _ = episode
                        np.testing.assert_array_equal(run.states[0], initial_states.setdefault(seed, run.states[0].copy()))
                        if case == "control":
                            control[name] = run
                        else:
                            assert_shared_prefix(control[name], run, start)
                        if index == 1 and case == "outward":
                            duplicate = execute(seed, case, authority=name, approximations=(approximation,), **settings[name])
                            assert_replay(run, duplicate[0])
                            np.testing.assert_array_equal(agent.selected_trace, duplicate[1].selected_trace)
                            replays += 1
                        rows.append(store_trial(output, writer, seed, case, name, start, pulses[case], episode,
                                                approximation, margin))
                    sample = signals(trials[ADAPTIVE], (approximation,))
                    offline.append({**sample, "seed": np.full(STEPS, seed), "case": np.full(STEPS, case),
                                    "frame": np.arange(STEPS), "coefficient": np.full(STEPS, coefficient)})
                if index % 12 == 0:
                    print(f"{output.name}: {index}/{len(SEEDS)} seeds", flush=True)
    finally:
        env.close()
    write_rows(output / "episodes.csv", rows)
    data = concatenate(offline)
    np.savez_compressed(output / "matched-support-measurements.npz", **data)
    return rows, data, {"trials": len(rows), "frames": len(rows) * (STEPS + 1), "verified_prefixes": prefixes,
                        "identical_action_pairs": duplicates, "replays": replays, "archived_replays": archival}


def summarize_control(rows):
    results = aggregate_selection(rows, METHODS)
    tactile = {key(row): row for row in rows if row["method"] == ADAPTIVE}
    pairs = [(row, tactile[key(row)]) for row in rows if row["method"] == FILTERED]
    scopes = {"disturbed": [pair for pair in pairs if pair[0]["condition"] != "control"],
              **{case: [pair for pair in pairs if pair[0]["condition"] == case] for case in CASES}}
    results["geometry_minus_tactile"] = {
        case: {name: bootstrap_effect(group, name) for name in
               ("dropped", "recovered_by_deadline", "recovery_and_goal", "final_yaw_error_deg")}
        for case, group in scopes.items()
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("runs/contact-yaw-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/geometry-support-v1"))
    args = parser.parse_args()
    protocol = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.previous / "frozen-finger-routes.json").read_text(encoding="utf-8"))
    if set(SEEDS).intersection((*protocol["test_seeds"], *protocol["selection_seeds"])) or (
        not set(DEVELOPMENT_SEEDS).issubset(protocol["test_seeds"])
    ):
        raise ValueError("Development must replay the earlier block and test must use fresh seeds")
    pulses = {case: Pulse(**protocol["pulse_config"][case]) for case in CASES}
    drive = Drive(**protocol["drive"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {
        "previous": str(args.previous), "environment": ENV_ID, "detector_threshold_m_s": protocol["detector_threshold_m_s"],
        "shared_correction": protocol["shared_correction"], "pulse_config": protocol["pulse_config"], "drive": protocol["drive"],
        "coefficients": protocol["coefficients"], "development_seeds": DEVELOPMENT_SEEDS, "test_seeds": SEEDS,
        "approximations": APPROXIMATIONS, "margin_grid_mm": MARGIN_GRID_MM,
        "minimum_development_recall": MIN_DEVELOPMENT_RECALL, "offline_reference_arm": ADAPTIVE,
        "label": "summed normal force on the cube per finger", "label_force_threshold_n": SUPPORT_THRESHOLD_N,
        "touch_threshold_n": SUPPORT_THRESHOLD_N, "closed_loop_filter": "current loaded site proximity on candidate finger",
    })
    gym.register_envs(gymnasium_robotics)
    started = time.monotonic()
    development, replays = collect_development(args.previous, args.output, protocol, frozen["choices"], pulses, drive)
    fit = fit_filter(development)
    write_json(args.output / "filter-before-test.json", {**fit, "exact_development_replays": replays})
    selected = fit["selected"]
    approximation, margin = selected["approximation"], selected["margin_mm"] / 1000
    print(f"Frozen support filter: {selected}", flush=True)

    common = pulses, drive, protocol["detector_threshold_m_s"], frozen["choices"], approximation, margin
    trials, offline, reports, initial_states = [], [], {}, {}
    for coefficient in protocol["coefficients"]:
        label = f"{coefficient:.2f}"
        folder = args.output / f"mu-{label}"
        rows, measurements, audit = run_coefficient(folder, coefficient, common=common, initial_states=initial_states,
                                                   previous=args.previous)
        for row in rows:
            row["coefficient"] = label
        trials.extend(rows)
        offline.append(measurements)
        reports[label] = {"offline": evaluate_support(measurements, approximation, margin),
                          "control": summarize_control(rows), "audit": audit}
        write_json(folder / "summary.json", reports[label])
    write_json(args.output / "summary.json", {
        "filter": selected, "offline": evaluate_support(concatenate(offline), approximation, margin),
        "control": summarize_control(trials), "by_coefficient": reports,
        "elapsed_seconds": time.monotonic() - started,
    })
    print(f"Completed matched geometry-support benchmark: {args.output}", flush=True)


if __name__ == "__main__":
    main()
