# Reproduce the experiments

Follow the environment setup in the README first. Run the commands from the repository root in order. Each output directory must be new. This sequence creates the intermediate protocols and trajectories needed by the latest replication. It includes policy training and multiple simulation batches.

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
