# Tactile grasp recovery with Shadow Hand

Can advance warning of contact loss help a dexterous hand recover a cube during an in-hand turn? This research project uses MuJoCo, Gymnasium Robotics, Shadow Hand, and the 92-channel tactile variant of the block rotation environment. It evaluates offline contact-loss prediction separately from simulated closed-loop recovery.

## Final result

Regrasping at the reactive change-in-velocity alarm (Δv) reduced falls from **543 to 469** in 2,304 paired perturbed episodes per arm. The absolute reduction was **3.21 percentage points** (95% seed-clustered CI, 2.34 to 4.12).

In the final offline comparison, adding signed cube motion and per-finger load redistribution covered **175 of 619 late losses (28.27%)**. The rule exceeded the no-pulse alarm cap (**113 versus 96**) and retained **13 of 24** useful Δv alerts. The experiments establish the benefit of the reactive regrasp in the tested simulation. The effect of those earlier alerts on closed-loop recovery and rotation remains open.

| Resource | Contents |
| --- | --- |
| [Final scientific report](INFORME_CIENTIFICO.md) | Methods, final results, conclusions and limitations in Spanish |
| [Research summary](RESEARCH.md) | English overview and links to the main evidence |
| [Reproduction guide](REPRODUCE.md) | Environment and experiment commands |
| [Results index](results/README.md) | Protocols, metrics, plots and frame-level results |
| [Experiment log](BITACORA.md) and [roadmap](ROADMAP.md) | Chronology and status of the research |
| [Full experiment archive](ARTIFACTS.md) | What the generated `runs/` tree contains and how to request it |

## Run a seeded example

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

[Environment documentation](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block_touch_sensors/)
