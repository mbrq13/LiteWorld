# Research and design record

## Question

Does conditioning a command-level transition model on the last second of interaction improve prediction and tracking under dynamics shifts, when the underlying Go2 gait policy already has short-term memory? The primary intervention compares B3 with B2. B0 and B1 estimate the value of planning relative to simpler controllers. The planner never steps a second simulator. This is supervised system identification plus MPC. There is no reward-driven update to the gait policy.

## Principles and scope

| Source | Decision in LiteWorld | Boundary |
|---|---|---|
| [Yang et al., CoRL](https://proceedings.mlr.press/v100/yang20a.html) | Use a structured action space, train on free rollouts and measure planning latency. Velocity commands supply a strong gait prior. | No direct leg trajectory search or real robot latency compensation. Sample counts exclude the base policy's training. |
| [Kumar et al., RMA](https://arxiv.org/abs/2107.04034) | Separate high-rate locomotion from slower adaptation with a history encoder. | The context conditions a predictor. There is no privileged teacher for this encoder and no claim of hardware transfer. |
| [Lee et al., CaDM](https://proceedings.mlr.press/v119/lee20g.html) | Factor local context estimation from a shared conditional predictor. | Forward prediction only. The latent can encode gait phase or tracking bias and need not identify physical parameters. |
| [Chua et al., PETS](https://arxiv.org/abs/1805.12114) | Optimize a distribution of candidate plans. Propagate each member separately and penalize disagreement. | Three deterministic initializations trained on the same episodes. Variance is an uncalibrated proxy, without aleatoric heads, bootstrap or stochastic trajectory sampling. |
| [Nagabandi et al.](https://arxiv.org/abs/1803.11347) | Treat the dynamics as locally persistent and adapt from recent transitions after within-episode switches. | No meta-gradients or evaluation-time weight updates. Changes inside the planning horizon remain unpredictable. |
| [Hansen et al., TD-MPC](https://www.nicklashansen.com/td-mpc/) | Use short rollouts for local, task-specific optimization. | Observable state and explicit cost. No learned value, terminal bootstrap or TD objective. |
| [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) | Cross-check the availability of a public Go2 MJCF and per-model licensing. | Use the policy distributor's paired model to avoid introducing a deployment mismatch. |
| [Go2 CTS distribution](https://github.com/yryr101/wty_go2_rl_gym/tree/004304b8b77bf31461bc4910dc77e0432b492362) | Use the small TorchScript CTS variant specified in the deployment README and available alongside MoE. Match its YAML and inference path. | The YAML actively points to MoE. This study explicitly selects the non-MoE alternative. Its own adaptation may reduce the incremental benefit of a second history. |
| [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) | Check the upstream robot configuration and deployment conventions. | That revision ships Go2 training configuration without the matching Go2 MuJoCo deployment YAML. No Isaac dependencies or training stack are required. |

## Controller and observation contract

The fixed [deployment configuration](https://github.com/yryr101/wty_go2_rl_gym/blob/004304b8b77bf31461bc4910dc77e0432b492362/deploy/deploy_mujoco/configs/go2.yaml) and [inference implementation](https://github.com/yryr101/wty_go2_rl_gym/blob/004304b8b77bf31461bc4910dc77e0432b492362/deploy/deploy_mujoco/deploy_go2.py) specify FL, FR, RL, RR and hip, thigh, calf within each leg. MuJoCo stores a scalar-first free quaternion, world translation velocity and body angular velocity. At 50 Hz CTS consumes 45 floats in this order.

| Channels | Input |
|---|---|
| 0–2 | Body angular velocity × 0.25 |
| 3–5 | World down expressed in the body frame |
| 6–8 | Forward, lateral and yaw command × [2, 2, 0.25] |
| 9–20 | Joint displacement from home in radians |
| 21–32 | Joint velocity × 0.05 |
| 33–44 | Previous 12 raw CTS outputs |

Home hip angles are +0.1 left and −0.1 right. Thigh angles are 0.8 front and 1.0 rear. Calves are −1.5. Each target is home plus 0.25 times the output. PD gains are 20 and 0.5 at 500 Hz. Joint torque clips at ±23.7, ±23.7, ±35.55 N m before simulated effectiveness. The policy's five-frame history resets before 0.4 s of zero-command settling. All methods share outer limits ±[1.65, 0.7, 1.6] and corrections bounded by ±[0.36, 0.28, 0.46]. The first ten commands for every learned planner are nominal.

The nine-dimensional state contains interval means of body vx, vy, yaw rate over five CTS cycles, then endpoint gravity x/y, angular rates x/y, ground-normal clearance and body vertical speed. Gravity x/y encodes tilt on the upright hemisphere. Absolute yaw and position are omitted by design. Joint encoders, IMU-like attitude/rates, commands and previous policy outputs are proprioceptive or internal. Translation velocity and clearance are **idealized** odometry and terrain ranging computed from simulator geometry. They would require estimation on hardware. No contact classifier is assumed. Physical parameters, force, global pose, absolute world velocity, event flags and torque telemetry are excluded from the feature path. Joint slices come from the tail of qpos and qvel. Realized torques remain audit-only to avoid revealing motor gain directly.

A history row at time t contains s[t], 12 joint positions, 12 joint rates, the last CTS output of the preceding interval and u[t−1]. The MLP maps 10 × 48 inputs through 96 SiLU units to 16 tanh features. In an imagined rollout, hold that context constant. Each step adds a residual in normalized coordinates from three 224-unit SiLU hidden layers. All nine variables are propagated by the model. No imaginary future joint data, simulator queries, future reference changes or disturbance times are supplied. This closure approximates partially observed contact and hidden CTS dynamics.

Training uses train-only mean and standard deviation, FP32 AdamW, gradient norm clipping at 1, weight decay 0.001, batch size 512, 55 epochs maximum and patience 8. Loss is 0.35 times normalized one-step MSE plus 0.65 times the mean MSE over all six free steps including the first. Single uses one step and selects on one-step validation. B2 has 105,737 parameters versus 157,049 in B3. Capacity and access to joint/action histories change together, limiting causal attribution to dynamic adaptation alone.

CEM samples 64 time-correlated proposals with a warm start, retaining eight elites for each of two rounds. The mean first action is applied at 10 Hz. The current reference is held for six steps. Squared errors use diagonal weights (1, 1, 0.4) for tracking, intervention (×0.15), command differences (×0.09) and B4 member variance (×0.6). Add 1.2 times squared horizontal gravity, 0.008 times squared roll/pitch rates and 5 times squared clearance deficit below 0.29 m. Recompute context at the next real transition.
