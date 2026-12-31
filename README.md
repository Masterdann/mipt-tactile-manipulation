# Tactile grasp recovery with Shadow Hand

Can advance warning of contact loss help a dexterous hand recover a cube during an in-hand turn? This research project uses MuJoCo, Gymnasium Robotics, Shadow Hand, and the 92-channel tactile variant of the block rotation environment. It evaluates offline contact-loss prediction separately from simulated closed-loop recovery.

## Main results

- **Touch works as an alarm in this simulation.** A new catch-and-resume maneuver triggered by touch alone reduced falls from **190 to 48** in 2,304 paired trials with upward forces. The change-in-velocity alarm (Δv), which reads the exact cube pose, left 57. Triggering at another seed's alarm time left 113.
- **The maneuver brought the largest gain.** With the same Δv alarm, falls went from 194 with the earlier regrasp to 45, and successful turns from 830 to 1,709.
- **Touch still trails Δv under varied forces.** Across 14 forces and 16,128 trials it left 1,949 falls, against 5,739 without a maneuver and 1,749 with Δv. It missed the preset 1-point margin (+1.24 points, 99.2% CI 0.66 to 1.81).
- **The hand can also work without seeing the cube.** With the cube yaw estimated from touch, joint angles and past commands, falls matched the exact yaw (2,912 and 2,945 of 19,584). It completed 5.31 points fewer turns, just beyond the preset 5-point margin.
- **It helps with unfamiliar cubes, with less precision.** Without retraining, falls went from 2,283 to 765 of 6,144 with sides of 4.5 and 5.5 cm, and from 877 to 246 with half and double weight. It missed the preset margins for falls against Δv and for turns against the exact yaw.
- **Training on varied cubes fixes false alarms and recovers turns, not falls.** On cubes kept out of training, false alarms with another weight went from 1,258 to 74 of 1,536, and turns with another size from 1,451 to 1,831 of 6,144. Falls did not improve (716 and 732; 233 and 273), and most of the gap to Δv comes from the sideways push.
- **Tuning the maneuver on varied cubes cuts the remaining falls.** With the same touch networks, on cubes kept out of tuning and 7,680 trials per group, falls went from 1,011 to 581 with another size and from 347 to 170 with another weight, with more turns. All eight preset rules were met. The sideways push still causes most of the remaining falls.
- **Imperfect hardware weakens the system but does not cancel it.** Without retraining, it prevented most falls under all eight faults tested, but met only 12 of 25 preset rules. With sensors 80 ms late, falls rose from 149 to 373 of 3,840, against 809 without the maneuver. With no faults and the same maneuver, the exact-pose alarm left 87.

The yaw is estimated from a given starting point, and the first networks were trained on a single cube size and weight. The original offline coverage criterion was not met. A corrected one, proposed after seeing that failure, was met on two new cohorts.

| Resource | Contents |
| --- | --- |
| [Scientific report](docs/INFORME_CIENTIFICO.md) | Methods, results, conclusions and limitations in Spanish, updated 29 December 2026 |
| [Project review and next steps](docs/VALORACION.md) | Assessment, open problems and proposed experiments in Spanish |
| [Closed-loop touch pilot](docs/PILOTO_LAZO_CERRADO.md) | Exploratory six-arm pilot of the touch-only alarm in Spanish |
| [Closed-loop confirmation](docs/CONFIRMACION_LAZO_CERRADO.md) | 384-seed test of a light grip and the touch-only alarm in Spanish |
| [Recovery ceiling](docs/TECHO_DE_RECUPERACION.md) | Hindsight search for avoidable falls, in Spanish |
| [Catch-and-resume maneuver](docs/MANIOBRA_ACOGER_Y_SEGUIR.md) | New maneuver confirmed on 384 new seeds, in Spanish |
| [Maneuver without an alarm](docs/MANIOBRA_SIN_ALARMA.md) | Fixed starts and separate maneuver parts, in Spanish |
| [Retrained touch alarm](docs/AVISO_TACTIL_REENTRENADO.md) | Touch alarm with sensor noise, confirmed on 384 new seeds, in Spanish |
| [Corrected criterion and unseen forces](docs/CRITERIO_CORREGIDO_Y_FUERZAS_NUEVAS.md) | Results on 384 new seeds and 14 unseen forces, in Spanish |
| [Touch alarm for many directions](docs/AVISO_EN_MUCHAS_DIRECCIONES.md) | Retrained on varied pushes and tested on 384 new seeds, in Spanish |
| [Turning without seeing the cube](docs/ANGULO_ESTIMADO.md) | Cube yaw estimated without its pose, tested on 384 new seeds, in Spanish |
| [Cubes of another size and weight](docs/CUBOS_NUEVOS.md) | Frozen system on six unfamiliar cubes, without retraining, in Spanish |
| [Networks retrained on varied cubes](docs/CUBOS_VARIADOS.md) | Compared with the earlier networks on cubes kept out of training, in Spanish |
| [Maneuver tuned on varied cubes](docs/MANIOBRA_CUBOS_VARIADOS.md) | Fewer falls and more turns on cubes kept out of tuning, in Spanish |
| [Imperfect sensors and motors](docs/HARDWARE_IMPERFECTO.md) | Frozen system with delays, dead touch channels, motor errors and low friction, in Spanish |
| [Research summary](docs/RESEARCH.md) | English overview and links to the main evidence |
| [Reproduction guide](docs/REPRODUCE.md) | Environment and experiment commands |
| [Results index](results/README.md) | Protocols, metrics, plots and frame-level results |
| [Experiment log](docs/BITACORA.md) and [roadmap](docs/ROADMAP.md) | Chronology and status of the research |
| [Full experiment archive](docs/ARTIFACTS.md) | What the generated `runs/` tree contains and how to request it |

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/` | All scripts. `collect_*` records data, `train_*` and `tune_*` fit models, `run_*` runs experiments, `analyze_*`, `diagnose_*` and `plot_*` study the outputs |
| `docs/` | Report, experiment log, roadmap and reproduction guide |
| `results/` | Versioned protocols, metrics and figures |
| `runs/` | Generated outputs, ignored by Git |

Run every command from the repository root.

## Run a seeded example

Use Python 3.12. The tested physics stack is MuJoCo 3.3.7 and Gymnasium Robotics 1.4.2.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/record_rollout.py --compare-pulse --no-video --output runs/pulse-smoke
```

The smoke run compares a seeded reference trajectory and a perturbed one. The output contains per-frame tactile and contact measurements. Omit `--no-video` to render the rollout on a machine with a working MuJoCo rendering backend. Use a fresh output directory for each run.

## Reproduce the offline benchmark

```bash
python experiments/collect_offline.py --output runs/offline-data-repro
python experiments/train_offline.py --data runs/offline-data-repro --output runs/offline-repro
python experiments/analyze_reaction_window.py --data runs/offline-data-repro --offline runs/offline-repro --output runs/reaction-window-repro
```

The data collector keeps all variants of a seed in the same split. The benchmark predicts contact loss within five 40 ms steps and compares persistence, a linear trend, a thumb rule, and short PyTorch MLPs. Thresholds are set on validation data. Check the [recorded offline metrics](results/offline-v1/metrics.json) and the [missed-event record](results/offline-v1/missed-event.json).

[Environment documentation](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block_touch_sensors/)
