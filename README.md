# Tactile grasp recovery with Shadow Hand

Can advance warning of contact loss help a dexterous hand recover a cube during an in-hand turn? This research project uses MuJoCo, Gymnasium Robotics, Shadow Hand, and the 92-channel tactile variant of the block rotation environment. It evaluates offline contact-loss prediction separately from simulated closed-loop recovery.

## Start here

Use Python 3.12. The tested physics stack is MuJoCo 3.3.7 and Gymnasium Robotics 1.4.2.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python record_rollout.py --compare-pulse --no-video --output runs/pulse-smoke
```

The smoke run compares a seeded reference trajectory and a perturbed one. The output contains per-frame tactile and contact measurements. Omit `--no-video` to render the rollout on a machine with a working MuJoCo rendering backend. Use a fresh output directory for each run.

## Reproduce the offline benchmark

```bash
python collect_offline.py --output runs/offline-data-repro
python train_offline.py --data runs/offline-data-repro --output runs/offline-repro
python analyze_reaction_window.py --data runs/offline-data-repro --offline runs/offline-repro --output runs/reaction-window-repro
```

The data collector keeps all variants of a seed in the same split. The benchmark predicts contact loss within five 40 ms steps and compares persistence, a linear trend, a thumb rule, and short PyTorch MLPs. Thresholds are set on validation data. Check the [recorded offline metrics](results/offline/metrics.json) and the [missed-event record](results/offline/missed-event.json).

## What the simulation showed

In the latest preregistered replication, 256 new seeds were crossed with two perturbation directions and three friction settings. All three controllers shared the detector and verified resumption rule. The directed reinforcement led to 457 falls versus 467 with the existing controller, out of 1,536 trials per controller. It prevented 21 falls and introduced 11. The paired difference was −0.65 percentage points, with a 95% seed-clustered interval from −1.37 to +0.07. The existing regrasp remains the reference. These are simulation results.

- [Research log and roadmap](RESEARCH.md)
- [Step-by-step reproduction of the closed-loop experiments](REPRODUCE.md)
- [Frozen replication protocol](results/pause-boost-replication/protocol.json)
- [Replication metrics by direction and friction](results/pause-boost-replication/summary.json)
- [Frame-level aggregate series aligned to the shared alarm](results/pause-boost-replication/alarm-aligned-frames.csv)

The repository includes source, instructions, and selected research outputs. Full simulation traces, generated checkpoints, and rendered rollouts are generated locally under `runs/`.

[Environment documentation](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block_touch_sensors/)
