"""Closed-loop pilot of a touch-only early alarm against timing and grip controls.

calibrate: train five touch-only MLPs on archived nominal trajectories, freeze thresholds and decision rules.
pilot:     run six matched arms on new seeds.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn

from analyze_stable_support_frames import sensor_channels
from collect_gradual_feasibility import GRADUAL
from record_rollout import MIN_SUPPORTING_FINGERS, PULSE_START_STEP, STABLE_SAMPLES, SUPPORT_THRESHOLD_N, TOUCH_CHANNELS
from run_alarm_intervention import (
    ACTUATORS, DIRECTION, ENV_ID, FIXED_THRESHOLD, FRICTIONS, STEPS, Drive, Pulse, controller_from,
    evaluation_start, matched_reset, read_json, run_episode, sensor_groups, write_json, write_rows,
)
from run_closed_loop import RECOVERY_SPEED_M_S, compute_outcomes
from run_grip_comparison import LIGHT_GRIP
from run_yaw_dose import DoseController


SEEDS = tuple(range(10600, 10664))
SMOKE_SEEDS = (10590, 10591)
PROFILES = {name: GRADUAL[name] for name in ("control", "ramp", "ramp20")}
RAMPS = ("ramp", "ramp20")
ARMS = ("continue", "dv", "touch", "either", "yoked", "light_grip")
LIGHT_ARMS = ("light_grip", "light_touch")  # light_touch is only used by run_light_touch_confirmation.py
TOUCH_ARMS = {"touch": "touch", "either": "either", "light_touch": "touch"}
HISTORY = 4
FIRST_FRAME = PULSE_START_STEP + STABLE_SAMPLES
TRAINING_SEEDS = tuple(range(100, 105))
VELOCITY_FACTORS = (1.0, 1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)
TARGET_WINDOW, USEFUL_LEAD = 24, (2, 5)
TRAIN_DATA = ("directional-coverage-data-v1/train", "gradual-feasibility-data-v1/test")
CALIBRATION_DATA = ("directional-coverage-data-v1/calibration", "gradual-feasibility-data-v1/calibration")
BOOTS, BOOT_SEED, YOKE_SEED = 5000, 80176, 7731
MIN_DROP_RATE, MIN_NET_PP = .05, 1.0
RULES = {
    "informative_profile": f"Falls with 'continue' reach {MIN_DROP_RATE:.0%} of the trials of a ramp. "
                           "Rules below use the informative ramps pooled.",
    "improves": f"Net fall reduction vs continue of at least {MIN_NET_PP} percentage points",
    "touch_path": "touch improves, beats yoked and light_grip, and is at least as good as dv",
    "grip_path": "light_grip or yoked improves and is at least as good as touch",
    "controller_path": "no arm improves",
    "mixed": "anything else, reported as is",
    "status": "Point estimates choose the next experiment. The pilot supports no confirmatory claim.",
}


def frame_features(peaks):
    """Log load, load share and one-frame share change per finger. Last axis is the finger, the previous one time."""
    total = peaks.sum(axis=-1, keepdims=True)
    share = np.divide(peaks, total, out=np.zeros_like(peaks), where=total > 1e-9)
    change = np.diff(share, axis=-2, prepend=share[..., :1, :])
    return np.concatenate((np.log1p(peaks), share, change), axis=-1)


def stack_history(frames):
    pad = [(0, 0)] * frames.ndim
    pad[-2] = (HISTORY - 1, 0)
    padded = np.pad(frames, pad, mode="edge")
    return np.concatenate([padded[..., i:i + frames.shape[-2], :] for i in range(HISTORY)], axis=-1)


class TouchEnsemble:
    def __init__(self, path):
        with np.load(path) as saved:
            self.parts = {key: saved[key] for key in saved.files}

    def score(self, inputs):
        p = self.parts
        x = (inputs - p["center"]) / p["scale"]
        hidden = np.maximum(np.einsum("...i,mji->m...j", x, p["w0"]) + self._bias(p["b0"], x), 0)
        logits = np.einsum("m...j,mj->m...", hidden, p["w1"]) + p["b1"].reshape(-1, *[1] * (x.ndim - 1))
        return (1 / (1 + np.exp(-logits))).mean(axis=0)

    @staticmethod
    def _bias(bias, x):
        return bias.reshape(len(bias), *[1] * (x.ndim - 1), -1)


def first(mask):
    return np.where(mask.any(axis=1), mask.argmax(axis=1), -1)


def armed(ready):
    streak = ready.copy()
    for lag in range(1, STABLE_SAMPLES):
        streak &= np.pad(ready[:, :-lag], ((0, 0), (lag, 0)))
    return np.maximum.accumulate(streak, axis=1) & (np.arange(ready.shape[1]) >= FIRST_FRAME)


def load(root, names, channels, keep=None):
    blocks = []
    for name in names:
        with np.load(root / name / "nominal.npz") as archive:
            raw = {key: archive[key] for key in ("seed", "scenario", "pulse_start", "tactile", "loss_onset", "relative_speed",
                                                 "velocity_change", "reactive_alarm")}
        rows = np.ones(len(raw["seed"]), dtype=bool) if keep is None else np.isin(raw["scenario"], keep)
        raw = {key: value[rows] for key, value in raw.items()}
        peaks = np.stack([raw["tactile"][:, :STEPS, group].max(axis=-1) for group in channels], axis=-1)
        touching = (peaks >= SUPPORT_THRESHOLD_N).sum(axis=-1) >= MIN_SUPPORTING_FINGERS
        offset = np.arange(STEPS + 1)[None, :] - raw["pulse_start"][:, None]
        disturbed = raw["scenario"] != "control"
        blocks.append({
            "inputs": stack_history(frame_features(peaks)).astype(np.float32), "eligible": armed(touching),
            "velocity_gate": armed(touching & (raw["relative_speed"] <= RECOVERY_SPEED_M_S)),
            "velocity_change": raw["velocity_change"], "dv": first(raw["reactive_alarm"]),
            "target": first(raw["loss_onset"] & (offset > 0) & (offset <= TARGET_WINDOW) & disturbed[:, None]),
            "start": raw["pulse_start"], "control": ~disturbed,
        })
    return {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}


def fit(inputs, target, center, scale, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = (torch.from_numpy(inputs) - center) / scale, torch.from_numpy(target)
    net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    rate = y.mean()
    loss = nn.BCEWithLogitsLoss(pos_weight=(1 - rate) / rate)
    for _ in range(12):
        for batch in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad()
            loss(net(x[batch]).squeeze(-1), y[batch]).backward()
            optimizer.step()
    return [parameter.detach().numpy() for parameter in net.parameters()]


def useful(data, alarm):
    lead = data["target"] - alarm
    return (alarm >= 0) & (data["target"] >= 0) & (alarm > data["start"]) & (lead >= USEFUL_LEAD[0]) & (lead <= USEFUL_LEAD[1])


def describe(data, alarm):
    return {"control_alarms": int((alarm[data["control"]] >= 0).sum()), "controls": int(data["control"].sum()),
            "useful": int(useful(data, alarm).sum()), "losses": int((data["target"] >= 0).sum()),
            "alarmed_ramps": int((alarm[~data["control"]] >= 0).sum()), "ramps": int((~data["control"]).sum())}


def merge(a, b):
    return np.where(a < 0, b, np.where(b < 0, a, np.minimum(a, b)))


def velocity_alarm(data, factor):
    return first(data["velocity_gate"] & (data["velocity_change"] >= factor * FIXED_THRESHOLD))


def calibrate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    channels = sensor_channels(ENV_ID)
    train = load(args.archive, TRAIN_DATA, channels)
    calibration = load(args.archive, CALIBRATION_DATA, channels, keep=tuple(PROFILES))
    frame = np.arange(STEPS)[None, :]
    lead = train["target"][:, None] - frame
    mask = train["eligible"] & ((train["target"][:, None] < 0) | (lead > 0))
    positive = (train["target"] >= 0)[:, None] & (frame > train["start"][:, None]) & (lead >= USEFUL_LEAD[0]) & (lead <= USEFUL_LEAD[1])
    inputs, target = train["inputs"][mask], positive[mask].astype(np.float32)
    center, scale = inputs.mean(axis=0), np.maximum(inputs.std(axis=0), .01)
    with ProcessPoolExecutor(max_workers=len(TRAINING_SEEDS)) as pool:
        nets = list(pool.map(partial(fit, inputs, target, center, scale), TRAINING_SEEDS))
    w0, b0, w1, b1 = (np.stack([net[i] for net in nets]) for i in range(4))
    np.savez(args.output / "touch_ensemble.npz", center=center, scale=scale, w0=w0, b0=b0, w1=w1[:, 0], b1=b1[:, 0])

    score = TouchEnsemble(args.output / "touch_ensemble.npz").score(calibration["inputs"])
    score = np.where(calibration["eligible"], score, -np.inf)
    np.testing.assert_array_equal(velocity_alarm(calibration, 1.0), calibration["dv"])
    reference = describe(calibration, calibration["dv"])
    grid = np.unique(np.quantile(score.max(axis=1)[np.isfinite(score.max(axis=1))], np.linspace(0, 1, 801)))
    touch_alarms = [first(score >= threshold) for threshold in grid]

    def choose(factors):
        best = None
        for factor in factors:
            velocity = None if factor is None else velocity_alarm(calibration, factor)
            for threshold, touch in zip(grid, touch_alarms):
                result = describe(calibration, touch if velocity is None else merge(velocity, touch))
                if result["control_alarms"] > reference["control_alarms"]:
                    continue
                rank = (result["useful"], -result["control_alarms"])
                if best is None or rank > best[0]:
                    best = (rank, {"touch_threshold": float(threshold), "velocity_factor": factor, "calibration": result})
        return best[1]

    write_json(args.output / "frozen-before-pilot.json", {
        "detectors": {"dv": {"velocity_factor": 1.0, "calibration": reference}, "touch": choose([None]),
                      "either": choose(VELOCITY_FACTORS)},
        "training_frames": len(inputs), "positive_frames": int(target.sum()),
        "train_data": TRAIN_DATA, "calibration_data": CALIBRATION_DATA, "training_seeds": TRAINING_SEEDS,
        "threshold_rule": "Maximize alerts 2-5 frames before a loss with no more alarms in calibration controls than dv",
        "touch_inputs": "Per-finger tactile peak, load share and share change over four frames. Arming also uses touch only.",
        "pilot_seeds": SEEDS, "frictions": FRICTIONS, "profiles_n": PROFILES, "arms": {
            "continue": "Keep turning", "dv": "Regrasp at the fixed simulator-pose velocity-change alarm",
            "touch": "Regrasp at the touch-only alarm", "either": "Regrasp at the first of a recalibrated dv and touch",
            "yoked": "Regrasp at the touch alarm frame of another seed with the same friction and profile",
            "light_grip": f"Keep turning with +{LIGHT_GRIP} on thumb and opposing finger from frame {PULSE_START_STEP}"},
        "primary": "Falls, paired against continue, seed-clustered bootstrap", "rules": RULES,
    })
    print(json.dumps(read_json(args.output / "frozen-before-pilot.json")["detectors"], indent=1))


class PilotController(DoseController):
    def __init__(self, *args, arm, ensemble, detectors, scheduled=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm, self.ensemble, self.detectors, self.scheduled = arm, ensemble, detectors, scheduled
        self.touch_streak, self.touch_armed = 0, False
        self.touch_scores, self.touch_armed_trace = [], []

    def alarm_decision(self, gate, speed, tactile, peaks, yaw, position):
        score, dv_alarm = super().alarm_decision(gate, speed, tactile, peaks, yaw, position)
        frame = len(self.modes)
        recent = np.asarray(self.peaks_trace[-HISTORY - 1:])
        inputs = frame_features(recent)[-HISTORY:] if len(recent) > HISTORY else frame_features(recent)
        inputs = np.concatenate([np.repeat(inputs[:1], HISTORY - len(inputs), axis=0), inputs]).reshape(-1)
        touch_score = float(self.ensemble.score(inputs[None])[0])
        touching = np.count_nonzero(peaks >= SUPPORT_THRESHOLD_N) >= MIN_SUPPORTING_FINGERS
        self.touch_streak = self.touch_streak + 1 if touching else 0
        self.touch_armed |= self.touch_streak >= STABLE_SAMPLES
        ready = self.touch_armed and frame >= FIRST_FRAME
        self.touch_scores.append(touch_score)
        self.touch_armed_trace.append(ready)
        if self.arm in ("continue", "dv", "light_grip"):
            return score, dv_alarm
        if self.alerted:
            return score, False
        if self.arm == "yoked":
            return score, frame == self.scheduled
        settings = self.detectors[TOUCH_ARMS[self.arm]]
        alarm = ready and touch_score >= settings["touch_threshold"]
        if self.arm == "either":
            alarm |= bool(gate and self.velocity_changes[-1] >= settings["velocity_factor"] * FIXED_THRESHOLD)
        return score, bool(alarm)

    def __call__(self, tactile, action):
        action = super().__call__(tactile, action)
        if self.arm in LIGHT_ARMS and self.grip_digits:
            joints = list(self.select_regrasp_joints())
            action[joints] = np.clip(action[joints] + LIGHT_GRIP, -1.0, 1.0)
        return action


def run_shard(source, frozen, model, job):
    """Run some arms for a block of seeds at one friction. job = (friction, seeds, arms, schedule)."""
    friction, seeds, arms, schedule = job
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    prior, ensemble = read_json(source / "protocol.json"), TouchEnsemble(model)
    settings, drive = controller_from(prior).keywords, Drive(**prior["drive"])
    env = gym.make(ENV_ID)
    rows, traces = [], []
    try:
        raw = env.unwrapped
        groups = sensor_groups(raw)
        channels = [groups[digit] for digit in ACTUATORS]
        actuators = {digit: raw.model.actuator(name).id for digit, name in ACTUATORS.items()}
        reset = matched_reset(raw.model, friction)
        hold = np.zeros((STEPS, *env.action_space.shape), dtype=env.action_space.dtype)
        for seed in seeds:
            start = evaluation_start(seed)
            for case, profile in PROFILES.items():
                reference = None
                for arm in ("continue", *(arm for arm in arms if arm != "continue")):
                    scheduled = schedule.get((seed, case)) if schedule else None
                    controller = partial(PilotController, arm=arm, ensemble=ensemble, detectors=frozen,
                                         scheduled=scheduled, **settings)
                    method = "feedback" if arm in ("continue", "light_grip") else "regrasp"
                    run, agent, yaw = run_episode(env, seed, hold, method, drive, groups, actuators, start,
                                                  Pulse(DIRECTION, 0., len(profile)), controller=controller,
                                                  reset_scene=reset, pulse_profile_n=profile)
                    force = np.zeros(STEPS)
                    force[start:start + len(profile)] = profile
                    np.testing.assert_array_equal(run.applied_force, force)
                    alarms = np.flatnonzero(agent.alarms)
                    alarm = int(alarms[0]) if len(alarms) else None
                    if arm == "continue":
                        np.testing.assert_array_equal(run.actions, agent.nominal)
                        peaks = np.stack([run.states[:STEPS, -TOUCH_CHANNELS:][:, c].max(axis=-1) for c in channels], axis=-1)
                        offline = ensemble.score(stack_history(frame_features(peaks)))
                        np.testing.assert_allclose(agent.touch_scores, offline, rtol=0, atol=1e-9)
                        reference = run
                        if "continue" not in arms:
                            continue
                    else:
                        cut = STEPS if alarm is None else alarm
                        base = reference
                        if arm == "light_grip":
                            cut, light_reference = PULSE_START_STEP, run
                        elif arm == "light_touch":
                            base = light_reference
                        np.testing.assert_array_equal(run.states[:cut + 1], base.states[:cut + 1])
                        if arm != "light_grip":
                            assert agent.pause_frame == alarm
                    outcome, _ = compute_outcomes(run, start, yaw=yaw)
                    rows.append({
                        "seed": seed, "friction": friction, "profile": case, "arm": arm, "pulse_start": start,
                        "alarm_frame": alarm if arm not in ("continue", "light_grip") else None,
                        "resume_frame": agent.resume_frame, "dropped": outcome["dropped"],
                        "first_drop_frame": outcome["first_drop_frame"], "goal_reached": outcome["goal_reached"],
                        "losses_after_pulse": outcome["losses_after_pulse"],
                        "low_support_frames": outcome["low_support_frames"],
                        "final_yaw_error_deg": outcome["final_yaw_error_deg"],
                    })
                    traces.append({
                        "contact_forces": run.contact_forces.astype(np.float32),
                        "cube_in_palm_m": run.motion.cube_in_palm_m.astype(np.float32),
                        "cube_above_palm_m": run.motion.cube_above_palm_m.astype(np.float32),
                        "tactile_peaks": np.asarray(agent.peaks_trace, dtype=np.float32),
                        "actions": run.actions.astype(np.float32), "yaw_deg": yaw.astype(np.float32),
                        "touch_score": np.asarray(agent.touch_scores, dtype=np.float32),
                        "velocity_change": np.asarray(agent.velocity_changes, dtype=np.float32),
                    })
    finally:
        env.close()
    return rows, {key: np.stack([trace[key] for trace in traces]) for key in traces[0]}


def yoked_schedule(rows, seeds):
    """Give each seed the touch alarm frame of another seed, keeping rate and timing per friction and profile."""
    frames = {(row["friction"], row["profile"], row["seed"]): row["alarm_frame"] for row in rows if row["arm"] == "touch"}
    order = np.random.default_rng(YOKE_SEED).permutation(seeds).tolist()
    donor = dict(zip(order, order[1:] + order[:1]))
    return {mu: {(seed, case): frames[mu, case, donor[seed]] for seed in seeds for case in PROFILES} for mu in FRICTIONS}


def contrast(rows, seeds, sample, test, ref, metric="dropped"):
    table = {(row["seed"], row["friction"], row["profile"], row["arm"]): float(row[metric]) for row in rows}
    keys = sorted({key[:3] for key in table})
    delta = np.array([table[(*key, test)] - table[(*key, ref)] for key in keys])
    per_seed = np.zeros(len(seeds))
    np.add.at(per_seed, [seeds.index(key[0]) for key in keys], delta)
    trials = len(keys) / len(seeds)
    boot = per_seed[sample].mean(axis=1) / trials
    return {"delta_pp": 100 * float(delta.mean()), "ci_95_pp": (100 * np.quantile(boot, [.025, .975])).tolist(),
            "avoided": int((delta < 0).sum()), "new": int((delta > 0).sum()),
            "seed_sd_pp": 100 * float(per_seed.std(ddof=1) / trials), "trials": len(keys)}


def summarize(rows, seeds):
    sample = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(BOOTS, len(seeds)))

    def block(selected):
        arms = {}
        for arm in ARMS:
            own = [row for row in selected if row["arm"] == arm]
            post = [row["alarm_frame"] - row["pulse_start"] for row in own if row["alarm_frame"] is not None]
            arms[arm] = {"trials": len(own), "falls": sum(row["dropped"] for row in own),
                         "goals": sum(row["goal_reached"] for row in own), "alarms": len(post),
                         "alarms_before_or_at_pulse": sum(value <= 0 for value in post),
                         "median_alarm_after_pulse_frames": float(np.median(post)) if post else None}
        pairs = [(arm, "continue") for arm in ARMS[1:]] + [("touch", other) for other in ("dv", "yoked", "light_grip")]
        return {"arms": arms, "falls": {f"{a}_minus_{b}": contrast(selected, seeds, sample, a, b) for a, b in pairs},
                "goals": {f"{a}_minus_continue": contrast(selected, seeds, sample, a, "continue", "goal_reached") for a in ARMS[1:]}}

    by_profile = {case: block([row for row in rows if row["profile"] == case]) for case in PROFILES}
    rates = {case: by_profile[case]["arms"]["continue"]["falls"] / by_profile[case]["arms"]["continue"]["trials"] for case in RAMPS}
    informative = [case for case in RAMPS if rates[case] >= MIN_DROP_RATE]
    summary = {"by_profile": by_profile, "fall_rate_continue": rates, "informative_profiles": informative}
    if not informative:
        return {**summary, "decision": "no_informative_profile"}
    pooled = block([row for row in rows if row["profile"] in informative])
    gain = {arm: -pooled["falls"][f"{arm}_minus_continue"]["delta_pp"] for arm in ARMS[1:]}
    controls = max(gain["yoked"], gain["light_grip"])
    if max(gain.values()) < MIN_NET_PP:
        decision = "controller_path"
    elif controls >= MIN_NET_PP and controls >= gain["touch"]:
        decision = "grip_path"
    elif gain["touch"] >= MIN_NET_PP and gain["touch"] > controls and gain["touch"] >= gain["dv"]:
        decision = "touch_path"
    else:
        decision = "mixed"
    return {**summary, "pooled_informative": pooled, "net_falls_avoided_pp": gain, "decision": decision}


def plot(output, summary):
    names = {"continue": "Continuar", "dv": "Δv (pose)", "touch": "Solo tacto", "either": "Tacto o Δv",
             "yoked": "Momento ajeno", "light_grip": "Cierre leve"}
    fig = Figure(figsize=(10, 4), layout="constrained")
    for ax, (case, title) in zip(fig.subplots(1, 2), (("ramp", "Rampa de 320 ms"), ("ramp20", "Rampa de 800 ms"))):
        arms = summary["by_profile"][case]["arms"]
        bars = ax.bar(range(len(ARMS)), [arms[arm]["falls"] for arm in ARMS],
                      color=["#0f766e" if arm == "touch" else "#94a3b8" for arm in ARMS])
        ax.bar_label(bars)
        ax.set_xticks(range(len(ARMS)), [names[arm] for arm in ARMS], rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylabel(f"Caídas de {arms['continue']['trials']}")
        ax.margins(y=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "falls-by-arm.png", dpi=160)


def pilot(args):
    frozen = read_json(args.output / "frozen-before-pilot.json")
    seeds = list(SMOKE_SEEDS if args.smoke else SEEDS)
    assert args.smoke or seeds == frozen["pilot_seeds"]
    output = args.output / ("smoke" if args.smoke else "pilot")
    output.mkdir(exist_ok=False)
    blocks = [seeds[i::args.blocks] for i in range(args.blocks) if seeds[i::args.blocks]]
    shard = partial(run_shard, args.source, frozen["detectors"], args.output / "touch_ensemble.npz")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stage, arms in (("main", tuple(arm for arm in ARMS if arm != "yoked")), ("yoked", ("yoked",))):
            schedule = yoked_schedule(rows, seeds) if stage == "yoked" else {}
            jobs = [(mu, block, arms, schedule.get(mu)) for mu in FRICTIONS for block in blocks]
            for index, (new, traces) in enumerate(pool.map(shard, jobs)):
                rows.extend(new)
                np.savez_compressed(output / f"traces-{stage}-{index:02}.npz", **traces, **{
                    key: np.array([str(row[key]) for row in new]) for key in ("seed", "friction", "profile", "arm")})
                print(f"{stage} {index + 1}/{len(jobs)}", flush=True)
    assert len(rows) == len(seeds) * len(FRICTIONS) * len(PROFILES) * len(ARMS)
    write_rows(output / "episodes.csv", rows)
    summary = summarize(rows, seeds)
    write_json(output / "summary.json", summary)
    plot(output, summary)
    print(json.dumps({key: summary.get(key) for key in ("fall_rate_continue", "net_falls_avoided_pp", "decision")}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "pilot"))
    parser.add_argument("--archive", type=Path, default=Path("runs"), help="Folder with the archived nominal data")
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/touch-loop-pilot-v1"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--blocks", type=int, default=4, help="Seed blocks per friction")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (calibrate if args.phase == "calibrate" else pilot)(args)


if __name__ == "__main__":
    main()
