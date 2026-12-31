# Reproduce the experiments

Follow the [environment setup](../README.md#run-a-seeded-example). Run commands from the repository root. Each output directory must be new.

## Reproduce the final offline comparison

Restore the archived `runs/yaw-dose-v1/` reference from the [full experiment archive](ARTIFACTS.md), or regenerate that reference with the historical pipeline below. Collect training and calibration trajectories first, freeze the trained models and thresholds, and then evaluate the separately collected test cohort.

```bash
python experiments/collect_directional_coverage.py train --output runs/directional-data-repro
python experiments/collect_directional_coverage.py calibration --output runs/directional-data-repro
python experiments/run_directional_coverage.py calibrate --data runs/directional-data-repro --output runs/directional-repro
python experiments/collect_directional_coverage.py test --output runs/directional-data-repro
python experiments/run_directional_coverage.py test --data runs/directional-data-repro --output runs/directional-repro
```

The outputs include the protocol, frozen thresholds, paired summary, changed alarms, a compressed frame-level log and a plot. [Recorded final comparison](../results/directional-coverage-v1/summary.json)

## Reproduce the reactive regrasp comparison

With the same archived `runs/yaw-dose-v1/` reference, run `python experiments/run_support_gap_gate.py --output runs/support-gap-repro`. The output contains continue, regrasp-at-Δv and selective arms with matched perturbations. [Recorded paired comparison](../results/support-gap-gate-v1/summary.json)

## Reproduce the closed-loop touch pilot

This needs the archived `runs/yaw-dose-v1/`, `runs/directional-coverage-data-v1/` and `runs/gradual-feasibility-data-v1/`.

```bash
python experiments/run_touch_loop_pilot.py calibrate --output runs/touch-loop-repro
python experiments/run_touch_loop_pilot.py pilot --output runs/touch-loop-repro
```

[Recorded pilot](../results/touch-loop-pilot-v1/summary.json)

The 384-seed confirmation uses the versioned detector and only needs `runs/yaw-dose-v1/`.

```bash
python experiments/run_light_touch_confirmation.py --output runs/light-touch-repro
```

[Recorded confirmation](../results/light-touch-confirmation-v1/summary.json)

The recovery search reads the traces written by that confirmation.

```bash
python experiments/search_recovery_ceiling.py --data runs/light-touch-repro --output runs/recovery-ceiling-repro
python experiments/check_transferred_posture.py --data runs/light-touch-repro --search runs/recovery-ceiling-repro
```

[Recorded search](../results/recovery-ceiling-v1/summary.json)

Tune the maneuver again, or confirm the versioned one. Only the last command is needed for the confirmation.

```bash
python experiments/tune_catch_resume.py prepare --data runs/light-touch-repro --output runs/catch-resume-repro
python experiments/tune_catch_resume.py tune --output runs/catch-resume-repro
python experiments/run_catch_resume_confirmation.py --maneuver results/catch-resume-confirmation-v1/maneuver.json --output runs/catch-confirmation-repro
```

[Recorded confirmation of the maneuver](../results/catch-resume-confirmation-v1/summary.json)

Test the same maneuver without an alarm and each of its parts alone.

```bash
python experiments/run_always_on_confirmation.py --output runs/always-on-repro
```

[Recorded test without an alarm](../results/always-on-confirmation-v1/summary.json)

Retrain the touch alarm, or confirm the versioned one. Only the last command is needed for the confirmation.

```bash
python experiments/train_touch_alarm.py collect --output runs/touch-alarm-repro
python experiments/train_touch_alarm.py train --output runs/touch-alarm-repro
python experiments/run_touch_alarm_confirmation.py select --model runs/touch-alarm-repro
python experiments/run_touch_alarm_confirmation.py delay --model runs/touch-alarm-repro
python experiments/run_touch_alarm_confirmation.py confirm --model results/touch-alarm-confirmation-v1 --output runs/touch-alarm-confirmation-repro
```

[Recorded confirmation of the touch alarm](../results/touch-alarm-confirmation-v1/summary.json)

Repeat the frozen test with the corrected criterion and unseen forces. It took about 40 minutes with eight processes.

```bash
python experiments/run_touch_generalization.py run --output runs/touch-generalization-repro
```

[Recorded generalization test](../results/touch-generalization-v1/summary.json)

The alarm trained on many push directions uses its own data and a frozen network. The run takes about one hour with eight workers.

```bash
python experiments/train_multidirection_alarm.py collect --output runs/multidirection-alarm-repro
python experiments/train_multidirection_alarm.py train --output runs/multidirection-alarm-repro
python experiments/run_multidirection_confirmation.py run --output runs/multidirection-confirmation-repro
```

[Recorded many-direction test](../results/multidirection-alarm-v1/summary.json)

Estimate the cube yaw without its pose. Each round of data takes about ten minutes and the frozen test about 80 minutes with eight workers.

```bash
python experiments/train_yaw_estimator.py needs --output runs/yaw-estimator-repro
python experiments/train_yaw_estimator.py collect --round 0 --output runs/yaw-estimator-repro
python experiments/train_yaw_estimator.py train --output runs/yaw-estimator-repro
python experiments/train_yaw_estimator.py collect --round 1 --estimator runs/yaw-estimator-repro/yaw-estimator-0.pt --output runs/yaw-estimator-repro
python experiments/train_yaw_estimator.py train --output runs/yaw-estimator-repro
python experiments/train_yaw_estimator.py collect --round 2 --estimator runs/yaw-estimator-repro/yaw-estimator-1.pt --output runs/yaw-estimator-repro
python experiments/train_yaw_estimator.py train --output runs/yaw-estimator-repro
python experiments/run_estimated_yaw_confirmation.py run --output runs/estimated-yaw-repro
```

[Recorded estimated-yaw test](../results/estimated-yaw-v1/summary.json)

Test the same frozen networks and maneuver on cubes of another size and weight. The run took about 75 minutes with eight workers.

```bash
python experiments/run_new_cubes.py run --output runs/new-cubes-repro
```

[Recorded new-cubes test](../results/new-cubes-v1/summary.json)

Retrain the touch alarm and the yaw estimator on varied cubes. Data and training take about an hour, and the frozen test about 90 minutes, with eight workers. The test reads the recorded networks.

```bash
python experiments/train_varied_cubes.py alarm-collect --alarm runs/varied-repro/alarm
python experiments/train_varied_cubes.py alarm-train --alarm runs/varied-repro/alarm
python experiments/train_varied_cubes.py yaw-collect --round 0 --alarm runs/varied-repro/alarm --yaw runs/varied-repro/yaw
python experiments/train_varied_cubes.py yaw-train --yaw runs/varied-repro/yaw
python experiments/train_varied_cubes.py yaw-collect --round 1 --estimator runs/varied-repro/yaw/yaw-estimator-0.pt --alarm runs/varied-repro/alarm --yaw runs/varied-repro/yaw
python experiments/train_varied_cubes.py yaw-train --yaw runs/varied-repro/yaw
python experiments/train_varied_cubes.py yaw-collect --round 2 --estimator runs/varied-repro/yaw/yaw-estimator-1.pt --alarm runs/varied-repro/alarm --yaw runs/varied-repro/yaw
python experiments/train_varied_cubes.py yaw-train --yaw runs/varied-repro/yaw
python experiments/run_varied_cubes_confirmation.py run --output runs/varied-cubes-repro
```

[Recorded varied-cubes test](../results/varied-cubes-v1/summary.json)

Tune the maneuver on varied cubes with those networks, and repeat its frozen test:

```bash
python experiments/tune_varied_maneuver.py prepare --output runs/varied-maneuver-repro
python experiments/tune_varied_maneuver.py tune --output runs/varied-maneuver-repro
python experiments/run_varied_maneuver_confirmation.py run --output runs/varied-maneuver-confirmation-repro
```

[Recorded varied-maneuver test](../results/varied-maneuver-v1/summary.json)

Repeat the frozen test with imperfect sensors, motors and friction:

```bash
python experiments/run_imperfect_hardware.py run --output runs/imperfect-hardware-repro
```

[Recorded imperfect-hardware test](../results/imperfect-hardware-v1/summary.json)

## Historical pipeline

This sequence creates the intermediate protocols and trajectories for the earlier controller experiments and the directed-reinforcement replication. It includes policy training and multiple simulation batches. If using the regenerated reference for the final offline and paired comparisons, pass `--source runs/yaw-dose-repro` to the collectors and controller runner.

```bash
# Seeded pairs, pilot, and static plots
.venv/bin/python experiments/record_rollout.py --compare-pulse --no-video --output runs/pulse-repro
.venv/bin/python experiments/run_pilot.py --output runs/pilot-repro
.venv/bin/python experiments/run_reactive.py --output runs/reactive-repro

# Dataset, models, and lead-time analysis
.venv/bin/python experiments/collect_offline.py --output runs/offline-data-repro
.venv/bin/python experiments/train_offline.py --data runs/offline-data-repro --output runs/offline-repro
.venv/bin/python experiments/analyze_reaction_window.py --data runs/offline-data-repro --offline runs/offline-repro --output runs/reaction-window-repro

# Closed-loop comparisons and interventions
.venv/bin/python experiments/run_closed_loop.py --offline runs/offline-repro --output runs/closed-loop-repro
.venv/bin/python experiments/diagnose_correction.py --paired runs/closed-loop-repro --output runs/correction-diagnostic-repro
.venv/bin/python experiments/run_selective_recovery.py --output runs/selective-recovery-repro
.venv/bin/python experiments/run_pause_regrasp.py --output runs/pause-regrasp-repro
.venv/bin/python experiments/run_resume_ramp.py --previous runs/pause-regrasp-repro --output runs/resume-ramp-repro
.venv/bin/python experiments/train_turning_a.py --previous runs/pause-regrasp-repro --output runs/learn-turn-a-repro
.venv/bin/python experiments/tune_turning_a.py --previous runs/pause-regrasp-repro --confirm-updates 48 --time-limit 600 --output runs/learn-turn-a-perturbed-repro
.venv/bin/python experiments/train_tactile_abc.py --tuning runs/learn-turn-a-perturbed-repro --output runs/tactile-abc-repro
.venv/bin/python experiments/evaluate_reserved_friction.py --previous runs/tactile-abc-repro --output runs/tactile-friction-repro
.venv/bin/python experiments/run_explicit_forecast.py --previous runs/tactile-abc-repro --output runs/explicit-forecast-repro
.venv/bin/python experiments/run_explicit_forecast.py --previous runs/tactile-abc-repro --require-current-support --output runs/explicit-forecast-support-repro
.venv/bin/python experiments/plot_explicit_forecast.py runs/explicit-forecast-support-repro
.venv/bin/python experiments/run_grasp_verification.py --previous runs/explicit-forecast-support-repro --output runs/grasp-verification-repro
.venv/bin/python experiments/plot_grasp_verification.py runs/grasp-verification-repro
.venv/bin/python experiments/run_recovery_lead.py --previous runs/grasp-verification-repro --output runs/recovery-lead-repro
.venv/bin/python experiments/plot_recovery_lead.py runs/recovery-lead-repro
.venv/bin/python experiments/run_grip_comparison.py --previous runs/recovery-lead-repro --output runs/grip-comparison-repro
.venv/bin/python experiments/plot_grip_comparison.py runs/grip-comparison-repro
.venv/bin/python experiments/run_detector_fusion.py --previous runs/grip-comparison-repro --earlier runs/recovery-lead-repro --output runs/detector-fusion-repro
.venv/bin/python experiments/plot_detector_fusion.py runs/detector-fusion-repro
.venv/bin/python experiments/run_yaw_authority.py --previous runs/detector-fusion-repro --output runs/yaw-authority-repro
.venv/bin/python experiments/plot_yaw_authority.py runs/yaw-authority-repro
.venv/bin/python experiments/run_contact_yaw.py --previous runs/yaw-authority-repro --output runs/contact-yaw-repro
.venv/bin/python experiments/plot_contact_yaw.py runs/contact-yaw-repro
.venv/bin/python experiments/diagnose_contact_yaw.py runs/contact-yaw-repro
.venv/bin/python experiments/run_geometry_support.py --previous runs/contact-yaw-repro --output runs/geometry-support-repro
.venv/bin/python experiments/plot_geometry_support.py runs/geometry-support-repro
.venv/bin/python experiments/run_loaded_finger_yaw.py --previous runs/geometry-support-repro --output runs/loaded-finger-yaw-repro
.venv/bin/python experiments/plot_loaded_finger_yaw.py runs/loaded-finger-yaw-repro
.venv/bin/python experiments/run_yaw_dose.py --previous runs/loaded-finger-yaw-repro --output runs/yaw-dose-repro
.venv/bin/python experiments/plot_yaw_dose.py runs/yaw-dose-repro
.venv/bin/python experiments/run_pause_boost.py --previous runs/yaw-dose-repro --output runs/pause-boost-repro
.venv/bin/python experiments/plot_pause_boost.py runs/pause-boost-repro
.venv/bin/python experiments/run_pause_boost.py --previous runs/yaw-dose-repro --geometry-assisted --output runs/pause-boost-geometry-repro
.venv/bin/python experiments/plot_pause_boost.py runs/pause-boost-geometry-repro
.venv/bin/python experiments/run_pause_boost.py --previous runs/yaw-dose-repro --replicate runs/pause-boost-geometry-repro --replication-seeds 256 --output runs/pause-boost-replication-repro
.venv/bin/python experiments/plot_pause_boost.py runs/pause-boost-replication-repro
```

The replication stores per-episode traces and frame-level logs under its output directory. The checked-in results contain the frozen protocol, summary statistics, and alarm-aligned aggregate data.
