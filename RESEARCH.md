# Research summary

## Measurements

A finger supports the cube when the summed normal force of its MuJoCo finger–cube contacts is at least 0.05 N. A support-loss onset follows a stable grasp and marks the first of three consecutive samples with fewer than two supporting fingers. Simulation contact forces supply the labels. The offline predictors receive tactile readings. Support loss and a confirmed fall are measured separately.

The closed-loop benchmark uses matched initial states, deterministic external perturbations, and held-out seeds. It reports falls, recovery at a fixed deadline, yaw error, and joint recovery and rotation success. Frame-wise measurements include actual support, alarm timing, the applied actuator command, and resumption.

## Offline prediction

The dataset contains 420 episodes. Evaluation splits are grouped by seed, and the prediction horizon is 200 ms. On the recorded test split, persistence attained average precision of 0.306 and warned on 18 of 42 evaluable losses. The one-frame MLP attained 0.330 and warned on 11 of 42, with 5.0 false alarms per evaluated minute versus 13.2 for persistence. The eight-frame MLP attained 0.175. The missed-event trace records a failure in which the first tactile sample affected by the pulse coincided with the onset of contact loss. [Metrics](results/offline/metrics.json) · [Missed event](results/offline/missed-event.json)

## Simulated control

1. **Early interventions.** We compared reactive and predictive triggers under a shared intervention, tested finger-specific corrections, and studied how much lead time a recovery action can exploit. Early predictive scores supported an offline comparison and gave limited recovery gains with the initial fixed correction.
2. **Pause, regrasp, and resume.** We compared turning, pausing, active regrasp, and gradual drive resumption. A simulator pose check blocked resumption when the cube was outside the grasp zone. The detector and verified ramp were frozen for later intervention comparisons.
3. **Learned control.** The ablation compared proprioception and cube pose, tactile history added to those inputs, and the same tactile inputs with an auxiliary prediction loss. We evaluated frozen policies at held-out seeds and friction settings. The auxiliary prediction head learned the target. The measured control difference depended on the friction setting.
4. **Angular correction after resumption.** We validated finger contact using tactile readings and proximity to the cube, then calibrated the index and thumb. Requiring another finger in support reduced repeated support losses for the 160 ms correction relative to the same correction without the additional requirement. Drop outcomes in that experiment preceded completion of the ramp.
5. **Directed grip reinforcement during the pause.** The first study tested a tactile unloading rule. A second used cube proximity when the tactile rule could identify no qualifying target. In the 256-seed replication, directed reinforcement reduced falls from 279 to 269 out of 768 trials with the upward pulse. With the outward pulse, both the existing and directed policies had 188 falls out of 768. The main effect across directions fell short of the preregistered adoption criteria. [Protocol](results/pause-boost-replication/protocol.json) · [Results and intervals](results/pause-boost-replication/summary.json)

## Final findings

- **Reactive regrasp in simulation.** In 2,304 paired perturbed episodes, triggering the same regrasp at Δv instead of continuing prevented 87 falls and introduced 13. Falls declined from 543 to 469, an absolute reduction of 3.21 percentage points (95% seed-clustered CI, 2.34 to 4.12). [Paired results](results/support-gap-gate-v1/summary.json)
- **Alert substitution within budget.** In the 800 ms ramp, a frozen rule combining tactile and kinematic scores with a recalibrated Δv threshold gained nine useful warnings and lost one compared with Δv. It met both false-alarm caps and covered 7 of 621 late losses. [Alert substitution](results/reallocated-coverage-v1/summary.json)
- **Final signal comparison.** On 384 new seeds, adding signed cube motion and tactile load transfer increased late-loss coverage from 123 to 175 of 619. The expanded rule exceeded the no-pulse control cap (113 versus 96) and retained only 13 of 24 useful Δv alerts. Neither candidate met the criteria for a closed-loop test. [Final comparison](results/directional-coverage-v1/summary.json)

The study establishes a benefit from reactive regrasping in the tested simulation. Whether a budget-compliant advance warning improves closed-loop recovery and rotation remains open. Physical transfer would require calibrated sensing, measured latency and repeated hardware trials. [Scientific report](INFORME_CIENTIFICO.md)
