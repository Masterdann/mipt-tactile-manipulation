# Research log and next steps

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

## Next experiments

- Measure whether the tactile predictor can warn of a future support loss earlier at a fixed false-alarm budget. In the replication, the velocity-change detector already reacted in the first post-pulse frame for 761 of 768 trials in each direction.
- Freeze the intervention and the verified ramp. Compare persistence, the current detector, and the tactile predictor on new seeds. Evaluate false alarms and lead time together with falls, recovery, and yaw.
- Evaluate the information gap between simulator state and physical sensing. A hardware claim requires real-hand trials and calibrated sensing. An RGB-D extension could use a pose estimate under occlusion, building on MathMap QA.
