# Go2 control contract

At 50 Hz the learner reads a float32 row per world (45 CTS inputs, 12 frozen outputs and 12 previous offsets). It supplies 12 bounded normalized offsets. The simulator advances ten 2 ms PD steps, exposes reward, fall and timeout separately and retains the final observation until bootstrap. Reset only selected rows, including their base memory. Keep policy gradients outside physics. Use the original Go2 assets, joint order and shared GPU lock.

## Dynamics

Both backends take the checksum-verified flat RoboGauge model from cc.sim. The actuator input is gain times (20 times joint error minus 0.5 times velocity). Base targets use HOME plus 0.25 times the exported action. A tanh offset of at most 0.10 rad adds up to 2 units of PD input per joint before gain. This is a simulation design bound, not a hardware safety guarantee. The target itself is not projected to the joint limits. MuJoCo enforces the loaded model's constraints. The comparison uses this same gain convention for every policy.

The original MoE reshapes history with a leading dimension of one. Both adapters run the frozen normalizer, shift five frames explicitly, call the original encoder and actor, and retain independent histories. The simulator shares Warp buffers via Torch views and launches the captured step on Warp's stream. PD, fall and energy checks run at 500 Hz. A fall is any substep below 0.16 m or up cosine below 0.5. Episodes end after 150 controls. The final 25 controls must average at most 0.35 m/s error and 0.6 rad/s absolute yaw rate, with minimum up cosine at least 0.85.

## State

Diverse starts sample ticks 0, 40, 59, 75 and 96. A frozen rollout creates each bank on device with zero residual. Each row carries qpos, qvel, solver warm start, time, actor history, previous applied action and speed. New episodes clear the old disturbance schedule, residual and score window. The next step writes controls and force before integration. The model has no dynamic actuator activation. Native CPU evaluation shares a scratch MjData across independent rows and is serial.

The actor never gets simulator gain, fault type, schedule or true base speed. Validation uses a separate simulator, onset 50 and fixed level 1.21. Final native episodes use onset 53, fixed commands and fresh scenarios. Results are development diagnostics, not an untouched statistical holdout.
