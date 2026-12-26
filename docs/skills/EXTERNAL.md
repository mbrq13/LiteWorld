# RoboGauge Single | Level 5 subset

The [pinned benchmark](https://github.com/wty-yy/RoboGauge/tree/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b) used its two Go2 policies, with wave, stairs_fd and obstacle. Each row per arm comprises the original seed, additional mass in kg and friction combinations (0, 0, 1.0), (1, 1, 0.5), (2, 2, 1.5). This is an additional level, separate from [previous runs](../recovery/ROBOGAUGE.md). It is a subset of Single with no claim to the official full score.

The [adapter](../../src/liteworld/skills/external.py) intercepts the velocity channels of the policy observation. Timing, delay, goals, metric code and physics remain upstream. At 10 Hz the student uses a ten-tick history and a correction relative to the current upstream request. The held offset follows updates to this request at 50 Hz. Absolute bounds are 1 m/s per planar component and 1.5 rad/s. The policy receives available proprioception, a fixed 0.30 m clearance and the no-obstacle token. It lacks the internal task's odometry-based barrier segment and Guard planner. This is a transfer stress test with missing sensors. No external data were used for fitting.

All values below are base → intervention. The last three columns average the official goal-level mean fields. The error-named fields are benchmark scores, not SI-unit RMSE.

| Policy | Terrain | Success / 3 | quality_score | lin_vel_err | ang_vel_err |
|---|---|---:|---:|---:|---:|
| CTS | wave | 3 → 3 | .632 → .597 | .776 → .668 | .497 → .477 |
| CTS | stairs_fd | 3 → 3 | .512 → .516 | .629 → .545 | .361 → .358 |
| CTS | obstacle | 3 → 2 | .624 → .562 | .749 → .599 | .471 → .418 |
| MoE | wave | 3 → 3 | .678 → .649 | .778 → .672 | .574 → .541 |
| MoE | stairs_fd | 3 → 3 | .528 → .546 | .625 → .579 | .386 → .387 |
| MoE | obstacle | 3 → 3 | .642 → .657 | .757 → .714 | .498 → .500 |

Both unmodified policies completed every task. The adapter changed 4,092/6,071 CTS observations and 3,877/5,808 MoE observations beyond 0.001 command norm, including upstream restarts. The totals count modified policy calls and include any clipping. Frequent corrections and reduced linear velocity scores argue against deploying this transfer.

There were two runs with penetration warnings in the control arm and three in the intervention arm. The benchmark resets the current goal in that situation. Its friction metric also logged unmatched foot contacts. We kept the returned scores. The CTS intervention on obstacle seed 2 terminated for excessive roll at 2.511 rad. The first integration raised the returned exception after RoboGauge had produced the failure score. The wrapper now records a scored roll as a failure and propagates unexpected errors. Replaying this one task produced a byte-identical [official YAML](../../results/skills/roll_original.yaml). Count the task once.

[All ten fields by terrain](../../results/skills/external.csv) · [Base](../../results/skills/gauge_base.csv) · [Intervention](../../results/skills/gauge_skill.csv) · [Per-task official records](../../results/skills/gauge/)
