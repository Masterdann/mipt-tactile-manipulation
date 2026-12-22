"""Audit and plot confirmed drop timing for archived stable-support gate trials."""

import argparse
import csv
import json
from math import comb, fsum
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from record_rollout import TOUCH_CHANNELS

ARMS = ("continue", "intervene", "selective")
DISPLAY = {
    "continue": ("Continuar", "#475569"),
    "intervene": ("Intervenir siempre", "#2563eb"),
    "selective": ("Intervención selectiva", "#0f766e"),
}
HORIZON = 40
CASE_START = -5
CASE_FIELDS = ("drop_confirmed_at_frame", "height_above_palm_m", "supporting_fingers", "yaw_deg", "velocity_change_m_s")


def read_table(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def trace_path(source, pair, arm):
    saved = pair.get(f"trace_{arm}")
    if saved:
        return source / saved
    return source / f"mu-{float(pair['friction']):.2f}" / "traces" / f"{pair['seed']}-{pair['condition']}-{arm}.npz"


def check_gate(pair, alarm, observation, groups, rule):
    if alarm is None:
        assert pair["selected_arm"] == "continue"
        assert not pair["stable_gate_allows_omission"]
        assert pair["maneuver_omitted"] == "False"
        return
    start = alarm - rule["prior_frames"]
    samples = observation[start:alarm + 1, -TOUCH_CHANNELS:]
    peaks = np.array([[max(frame[channels]) for channels in groups] for frame in samples])
    loads = [sum(frame) for frame in peaks[:-1]]
    persistent = sum(all(peak >= rule["support_floor_n"] for peak in digit) for digit in peaks.T)
    omit = min(loads) >= rule["min_sum_of_digit_peaks_n"] and persistent >= rule["persistent_fingers"]
    np.testing.assert_allclose(min(loads), float(pair["stable_gate_history_min_load_n"]), rtol=0, atol=1e-12)
    assert persistent == int(pair["stable_gate_persistent_fingers"])
    assert omit == (pair["stable_gate_allows_omission"] == "True")
    assert pair["selected_arm"] == ("continue" if omit else "intervene")
    assert omit == (pair["maneuver_omitted"] == "True")


def read_case(source, pair, groups=None, rule=None):
    pulse = int(pair["pulse_start_action"])
    alarm = int(pair["first_alarm_frame"]) if pair["first_alarm_frame"] else None
    profiles, confirmed = {}, {}
    for arm in ARMS:
        with np.load(trace_path(source, pair, arm)) as trace:
            flags = trace["drop_confirmed_at_frame"]
            if len(flags) <= pulse + HORIZON:
                raise ValueError(f"{trace_path(source, pair, arm)} ends before p+{HORIZON}")
            np.testing.assert_array_equal(np.maximum.accumulate(flags), flags)
            assert bool(flags[-1]) == (pair[f"dropped_{arm}"] == "True")
            alarms = np.flatnonzero(trace["alarm"])
            assert alarms.tolist() == ([] if alarm is None else [alarm])
            profiles[arm] = flags[pulse:pulse + HORIZON + 1]
            confirmed[arm] = bool(flags[-1])
            if groups is not None and arm == "continue":
                check_gate(pair, alarm, trace["observation"], groups, rule)
    cont, treat, selected = (confirmed[arm] for arm in ARMS)
    expected_flags = {
        "rescue_available": cont and not treat,
        "rescue_lost": cont and not treat and selected,
        "rescue_retained": cont and not treat and not selected,
        "new_drop_vs_intervene": selected and not treat,
        "drop_avoided_vs_intervene": treat and not selected,
    }
    for key, value in expected_flags.items():
        if key in pair:
            assert (pair[key] == "True") == value, (key, pair)
    chosen = pair["selected_arm"]
    np.testing.assert_array_equal(profiles["selective"], profiles[chosen], err_msg=str(pair))
    return profiles, confirmed


def sensor_channels(environment):
    import gymnasium as gym
    import gymnasium_robotics

    from collect_offline import sensor_groups

    gym.register_envs(gymnasium_robotics)
    env = gym.make(environment)
    try:
        return [channels for digit, channels in sensor_groups(env.unwrapped).items() if digit != "pa"]
    finally:
        env.close()


def select_example(pairs):
    candidates = [pair for pair in pairs if pair["condition"] != "control"]
    for field, label in (
        ("rescue_lost", "Rescate perdido"),
        ("rescue_retained", "Rescate retenido"),
        ("drop_avoided_vs_intervene", "Caída evitada por el selector"),
        ("maneuver_omitted", "Maniobra omitida"),
    ):
        for pair in candidates:
            if pair.get(field) == "True":
                return pair, label
    return candidates[0], "Episodio perturbado"


def case_figure(source, output, example, label, step_s, groups, terminal_frame, stem="illustrative-case"):
    pulse = int(example["pulse_start_action"])
    alarm = int(example["first_alarm_frame"]) if example["first_alarm_frame"] else None
    indices = np.arange(max(0, pulse + CASE_START), terminal_frame + 1)
    onset = []
    units = ["Altura sobre la palma (m)", "Dedos con apoyo físico", "Giro alrededor de z (°)"]
    plotted_fields = list(CASE_FIELDS[1:4])
    if groups is not None:
        units.append("Suma de picos táctiles (N)")
        plotted_fields.append("tactile_peak_sum_n")
    figure = Figure(figsize=(10, 2.3 * len(units)), layout="constrained")
    axes = figure.subplots(len(units), 1, sharex=True)
    records = []
    for arm, style in zip(ARMS, ("--", "-", ":")):
        title, color = DISPLAY[arm]
        with np.load(trace_path(source, example, arm)) as trace:
            values = {name: trace[name] for name in CASE_FIELDS}
            if groups is not None:
                tactile = trace["observation"][:, -TOUCH_CHANNELS:]
                values["tactile_peak_sum_n"] = sum(tactile[:, channels].max(axis=1) for channels in groups)
            drop_frames = np.flatnonzero(values["drop_confirmed_at_frame"])
            onset.append(int(drop_frames[0]) - pulse if drop_frames.size else None)
            for ax, name in zip(axes, plotted_fields):
                ax.plot((indices - pulse) * step_s, values[name][indices], style, color=color, label=title)
            for i in indices:
                records.append({"arm": arm, "frame": int(i), "offset_from_pulse": int(i - pulse),
                                "relative_time_s": float((i - pulse) * step_s),
                                **{name: float(series[i]) for name, series in values.items()}})
    for ax, unit in zip(axes, units):
        ax.axvline(0, color="#64748b", linewidth=1, label="Inicio del pulso")
        if alarm is not None:
            ax.axvline((alarm - pulse) * step_s, color="#b45309", linestyle=":", linewidth=1, label="Alarma")
        ax.set_ylabel(unit)
    for offset, arm in zip(onset, ARMS):
        if offset is not None and CASE_START <= offset:
            axes[0].axvline(offset * step_s, color=DISPLAY[arm][1], alpha=.5, linewidth=1)
    axes[0].legend()
    axes[-1].set_xlabel("Tiempo relativo a la acción del pulso (s)")
    figure.suptitle(f"{label} · semilla {example['seed']} · μ={example['friction']} · {example['condition']}")
    figure.savefig(output / f"{stem}.png", dpi=160)
    write_table(output / f"{stem}-frames.csv", records)
    return dict(zip(ARMS, onset))


def plot_cumulative(output, rows, step_s):
    figure = Figure(figsize=(10.5, 6), layout="constrained")
    axes = figure.subplots(2, 3, sharex="col", sharey="row")
    for (ax, delta_ax), group, title in zip(axes.T, ("perturbed", "abrupt", "ramp"),
                                            ("Perturbados", "Pulso brusco", "Rampa")):
        traces = {arm: [r for r in rows if r["condition"] == group and r["arm"] == arm] for arm in ARMS}
        reference = np.array([r["risk"] for r in traces["intervene"]])
        for arm in ARMS:
            records = traces[arm]
            if records:
                style = "--" if arm == "continue" else "-"
                times = [r["offset_from_pulse"] * step_s for r in records]
                risk = np.array([r["risk"] for r in records])
                title_arm, color = DISPLAY[arm]
                ax.step(times, 100 * risk, where="post", label=title_arm, color=color, linestyle=style)
                if arm != "intervene":
                    delta_ax.step(times, 100 * (risk - reference), where="post", color=color, linestyle=style)
        ax.set_title(title)
        delta_ax.axhline(0, color="0.5", linestyle=":", linewidth=1)
        delta_ax.set_xlabel("Tiempo desde el pulso (s)")
    axes[0, 0].set_ylabel("Caídas confirmadas (%)")
    axes[1, 0].set_ylabel("Diferencia frente a intervenir\nsiempre (puntos porcentuales)")
    axes[0, 1].legend(fontsize=8, loc="upper left")
    figure.savefig(output / "cumulative-drops.png", dpi=160)


def evaluate(source, output):
    protocol = json.loads((source / "protocol.json").read_text())
    step_s = float(protocol["step_s"])
    pairs = sorted(read_table(source / "pairs.csv"), key=lambda r: (int(r["seed"]), float(r["friction"]), r["condition"]))
    rule = protocol.get("selection", {})
    groups = sensor_channels(protocol["environment"]) if "persistent_fingers" in rule else None
    if groups is not None:
        expected = {(seed, mu, profile) for seed in protocol["seeds"] for mu in protocol["frictions"]
                    for profile in protocol["pulse_profiles_n"]}
        actual = {(int(row["seed"]), float(row["friction"]), row["condition"]) for row in pairs}
        assert actual == expected and len(pairs) == len(expected)
    accumulators, terminal, counts = {}, {}, {}
    for pair in pairs:
        frame_flags, dropped = read_case(source, pair, groups, rule)
        scenarios = [pair["condition"]]
        if pair["condition"] != "control":
            scenarios.append("perturbed")
        for group in scenarios:
            counts[group] = counts.get(group, 0) + 1
            for arm in ARMS:
                key = group, arm
                accumulators.setdefault(key, np.zeros(HORIZON + 1, dtype=int))[:] += frame_flags[arm]
                terminal[key] = terminal.get(key, 0) + dropped[arm]
    rows = []
    for (group, arm), series in accumulators.items():
        rows.extend({"condition": group, "arm": arm, "offset_from_pulse": i, "relative_time_s": i * step_s,
                     "confirmed_drops": int(value), "pairs": counts[group], "risk": float(value / counts[group])}
                    for i, value in enumerate(series))
    previous = json.loads((source / "summary.json").read_text()) if (source / "summary.json").exists() else {}
    audited_groups = []
    for key, entry in (("perturbed", previous.get("primary_perturbed")), *previous.get("by_condition", {}).items()):
        if entry and "drops" in entry and key in counts:
            assert entry["pairs"] == counts[key], key
            assert entry["drops"] == {arm: terminal[key, arm] for arm in ARMS}, key
            audited_groups.append(key)
    if groups is not None:
        entries = [pair for pair in pairs if pair["condition"] != "control"]
        alarms = sum(bool(pair["first_alarm_frame"]) for pair in entries)
        omissions = sum(pair["maneuver_omitted"] == "True" for pair in entries)
        harmful_seeds = {pair["seed"] for pair in entries if pair["new_drop_vs_intervene"] == "True"}
        n = len(protocol["seeds"])
        h = len(harmful_seeds)
        primary = previous["primary_perturbed"]
        assert alarms == primary["alarms"] and omissions == primary["maneuvers_omitted"]
        assert h == primary["harmful_seed_count"]
        upper = primary["upper_one_sided_95_harm_seed"]
        if h == n:
            assert upper == 1.0
        else:
            tail = fsum(comb(n, k) * upper**k * (1 - upper)**(n - k) for k in range(h + 1))
            np.testing.assert_allclose(tail, .05, rtol=0, atol=1e-12)
        criteria = protocol["primary"]
        savings = bool(alarms) and omissions / alarms >= criteria["min_maneuvers_omitted_fraction_of_perturbed_alarms"]
        safety = upper <= criteria["max_exact_one_sided_95_harmful_seed_upper"]
        assert previous["decision"] == {"savings_passed": savings, "safety_passed": safety,
                                        "advance_candidate": savings and safety}
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cumulative-drops.csv", rows)
    plot_cumulative(output, rows, step_s)
    example, label = select_example(pairs)
    terminal_frame = int(protocol["terminal_frame"])
    onset = case_figure(source, output, example, label, step_s, groups, terminal_frame)
    recovery_loss = next((pair for pair in pairs if pair["condition"] != "control"
                          and pair["maneuver_omitted"] == "True" and pair["dropped_selective"] == "False"
                          and pair["recovered_by_deadline_intervene"] == "True"
                          and pair["recovered_by_deadline_selective"] == "False"), None)
    if groups is not None and recovery_loss is not None:
        case_figure(source, output, recovery_loss, "Omisión con pérdida de recuperación a 480 ms", step_s, groups,
                    terminal_frame, stem="omitted-recovery-loss")
    report = {
        "source": str(source), "pairs_verified": len(pairs), "step_s": step_s, "last_offset": HORIZON,
        "decisions_rebuilt_from_raw_tactile": len(pairs) if groups is not None else 0,
        "summary_groups_verified": audited_groups, "pairs": counts,
        "drops_confirmed_by_p40": {
            group: {arm: int(accumulators[group, arm][-1]) for arm in ARMS} for group in counts
        },
        "terminal_drops": {group: {arm: terminal[group, arm] for arm in ARMS} for group in counts},
        "example": {
            "label": label, "drop_confirmation_offset": onset,
            **{k: example.get(k) for k in ("seed", "friction", "condition", "pulse_start_action", "first_alarm_frame",
                                          "selected_arm", "stable_gate_history_min_load_n", "stable_gate_persistent_fingers")},
        },
        "omitted_recovery_loss": {key: recovery_loss[key] for key in ("seed", "friction", "condition",
                                  "pulse_start_action", "first_alarm_frame")} if recovery_loss else None,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Audited {len(pairs)} triplets and exported {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/stable-support-gate-v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.source, args.output or args.source / "frame-diagnostics")


if __name__ == "__main__":
    main()
