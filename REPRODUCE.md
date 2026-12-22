# Reproduce the experiments

Follow the [environment setup](README.md#run-a-seeded-example). Run commands from the repository root. Each output directory must be new.

## Reproduce the final offline comparison

Restore the archived `runs/yaw-dose-v1/` reference from the [full experiment archive](ARTIFACTS.md), or regenerate that reference with the historical pipeline below. Collect training and calibration trajectories first, freeze the trained models and thresholds, and then evaluate the separately collected test cohort.

```bash
python collect_directional_coverage.py train --output runs/directional-data-repro
python collect_directional_coverage.py calibration --output runs/directional-data-repro
python run_directional_coverage.py calibrate --data runs/directional-data-repro --output runs/directional-repro
python collect_directional_coverage.py test --output runs/directional-data-repro
python run_directional_coverage.py test --data runs/directional-data-repro --output runs/directional-repro
```

The outputs include the protocol, frozen thresholds, paired summary, changed alarms, a compressed frame-level log and a plot. [Recorded final comparison](results/directional-coverage-v1/summary.json)

## Reproduce the reactive regrasp comparison

With the same archived `runs/yaw-dose-v1/` reference, run `python run_support_gap_gate.py --output runs/support-gap-repro`. The output contains continue, regrasp-at-Δv and selective arms with matched perturbations. [Recorded paired comparison](results/support-gap-gate-v1/summary.json)

## Historical pipeline

This sequence creates the intermediate protocols and trajectories for the earlier controller experiments and the directed-reinforcement replication. It includes policy training and multiple simulation batches. If using the regenerated reference for the final offline and paired comparisons, pass `--source runs/yaw-dose-repro` to the collectors and controller runner.

```bash
# Seeded pairs, pilot, and static plots
.venv/bin/python record_rollout.py --compare-pulse --no-video --output runs/pulse-repro
.venv/bin/python run_pilot.py --output runs/pilot-repro
.venv/bin/python run_reactive.py --output runs/reactive-repro

# Dataset, models, and lead-time analysis
.venv/bin/python collect_offline.py --output runs/offline-data-repro
.venv/bin/python train_offline.py --data runs/offline-data-repro --output runs/offline-repro
.venv/bin/python analyze_reaction_window.py --data runs/offline-data-repro --offline runs/offline-repro --output runs/reaction-window-repro

# Closed-loop comparisons and interventions
.venv/bin/python run_closed_loop.py --offline runs/offline-repro --output runs/closed-loop-repro
.venv/bin/python diagnose_correction.py --paired runs/closed-loop-repro --output runs/correction-diagnostic-repro
.venv/bin/python run_selective_recovery.py --output runs/selective-recovery-repro
.venv/bin/python run_pause_regrasp.py --output runs/pause-regrasp-repro
.venv/bin/python run_resume_ramp.py --previous runs/pause-regrasp-repro --output runs/resume-ramp-repro
.venv/bin/python train_turning_a.py --previous runs/pause-regrasp-repro --output runs/learn-turn-a-repro
.venv/bin/python tune_turning_a.py --previous runs/pause-regrasp-repro --confirm-updates 48 --time-limit 600 --output runs/learn-turn-a-perturbed-repro
.venv/bin/python train_tactile_abc.py --tuning runs/learn-turn-a-perturbed-repro --output runs/tactile-abc-repro
.venv/bin/python evaluate_reserved_friction.py --previous runs/tactile-abc-repro --output runs/tactile-friction-repro
.venv/bin/python run_explicit_forecast.py --previous runs/tactile-abc-repro --output runs/explicit-forecast-repro
.venv/bin/python run_explicit_forecast.py --previous runs/tactile-abc-repro --require-current-support --output runs/explicit-forecast-support-repro
.venv/bin/python plot_explicit_forecast.py runs/explicit-forecast-support-repro
.venv/bin/python run_grasp_verification.py --previous runs/explicit-forecast-support-repro --output runs/grasp-verification-repro
.venv/bin/python plot_grasp_verification.py runs/grasp-verification-repro
.venv/bin/python run_recovery_lead.py --previous runs/grasp-verification-repro --output runs/recovery-lead-repro
.venv/bin/python plot_recovery_lead.py runs/recovery-lead-repro
.venv/bin/python run_grip_comparison.py --previous runs/recovery-lead-repro --output runs/grip-comparison-repro
.venv/bin/python plot_grip_comparison.py runs/grip-comparison-repro
.venv/bin/python run_detector_fusion.py --previous runs/grip-comparison-repro --earlier runs/recovery-lead-repro --output runs/detector-fusion-repro
.venv/bin/python plot_detector_fusion.py runs/detector-fusion-repro
.venv/bin/python run_yaw_authority.py --previous runs/detector-fusion-repro --output runs/yaw-authority-repro
.venv/bin/python plot_yaw_authority.py runs/yaw-authority-repro
.venv/bin/python run_contact_yaw.py --previous runs/yaw-authority-repro --output runs/contact-yaw-repro
.venv/bin/python plot_contact_yaw.py runs/contact-yaw-repro
.venv/bin/python diagnose_contact_yaw.py runs/contact-yaw-repro
.venv/bin/python run_geometry_support.py --previous runs/contact-yaw-repro --output runs/geometry-support-repro
.venv/bin/python plot_geometry_support.py runs/geometry-support-repro
.venv/bin/python run_loaded_finger_yaw.py --previous runs/geometry-support-repro --output runs/loaded-finger-yaw-repro
.venv/bin/python plot_loaded_finger_yaw.py runs/loaded-finger-yaw-repro
.venv/bin/python run_yaw_dose.py --previous runs/loaded-finger-yaw-repro --output runs/yaw-dose-repro
.venv/bin/python plot_yaw_dose.py runs/yaw-dose-repro
.venv/bin/python run_pause_boost.py --previous runs/yaw-dose-repro --output runs/pause-boost-repro
.venv/bin/python plot_pause_boost.py runs/pause-boost-repro
.venv/bin/python run_pause_boost.py --previous runs/yaw-dose-repro --geometry-assisted --output runs/pause-boost-geometry-repro
.venv/bin/python plot_pause_boost.py runs/pause-boost-geometry-repro
.venv/bin/python run_pause_boost.py --previous runs/yaw-dose-repro --replicate runs/pause-boost-geometry-repro --replication-seeds 256 --output runs/pause-boost-replication-repro
.venv/bin/python plot_pause_boost.py runs/pause-boost-replication-repro
```

The replication stores per-episode traces and frame-level logs under its output directory. The checked-in results contain the frozen protocol, summary statistics, and alarm-aligned aggregate data.
