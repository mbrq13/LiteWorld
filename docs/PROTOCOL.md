# Experimental protocol

## Sources and seeds

All measurements use the same Go2 TorchScript policy and CPU MuJoCo integrator. Asset provenance and observation conventions are in [RESEARCH.md](RESEARCH.md). The asset downloader checks pinned Git blob IDs. The policy loader additionally verifies SHA-256. See [upstream notices](UPSTREAM_LICENSE.txt) for MIT contributions by Wu Tianyang and the inherited Unitree BSD 3-Clause terms. The pinned distribution includes the checkpoint, MJCF and geometry under a repository license with no separate grant specific to weights or meshes identified. This project omits those external files from Git. Review source terms before redistribution.

| Stage | Seeds | Unit |
|---|---|---|
| Pilot training and validation | 10000–10049, 30000–30009 | Whole 10 s episodes |
| Full train, validation, predictive test | 10000–10249, 30000–30029, 50000–50029 | Whole 10 s episodes, including the corresponding pilot subsets |
| World model initialization and shuffle | 71 for plain, ctx0 and single, 151 and 271 for ctx1 and ctx2 | FP32, epoch permutation seeded by 1000 × initialization + epoch |
| Difficulty and recalibration | 70000–70005, 71000–71009 | Independent scenario pilots |
| Planner validation | 80000–80003 | Same tasks for both candidate counts |
| Final comparison | 90000–90029 | Paired across all methods, reused across scenarios |
| Bootstrap | 9401 | 10,000 draws per contrast |

The prediction test and final control tasks have disjoint episode seeds. All splits are assigned before windowing. Each randomized physical tuple is unique across generated episodes. Exact nominal physics is intentionally reused in the nominal control condition. The three stress families share draws to vary one range at a time. Pooling them as independent trials would overstate precision.

## Exploration data

At reset draw slope in [−0.10, 0.10] rad. Draw two independent sets of friction [0.24, 1.2], added trunk mass [0, 3.2] kg, additional inertia factor [0.8, 1.3], and global motor effectiveness [0.68, 1]. All continuous draws are uniform. Increase trunk inertia proportionally to mass before applying the additional factor. Keep COM fixed. Apply friction to all geoms to avoid the default equal-priority maximum overriding a slippery plane. This also changes self-contact friction. The plane angle is compiled once per episode. State is preserved when mass and other parameters change at a random step 27–55 inclusive. Apply signed world-y force 20–105 N to the base for 0.1 s at step 60–84. Events are exogenous, with abrupt non-conservative parameter changes.

Hold each exploration reference for 5–19 ticks, sampling forward [0.12, 1.38], lateral ±0.48 m/s and yaw ±1.1 rad/s. Blend 37% previous command with 63% reference, add Gaussian noise with standard deviations [0.115, 0.09, 0.18] and clip. The data interface uses SI units. Each compressed file stores the following arrays after settling.

| Key | Shape | Meaning |
|---|---|---|
| seed, t | scalar, N+1 | Episode ID and time relative to first outer command |
| s, q, v | (N+1) × 9, 19, 18 respectively | Observed state and full audit qpos/qvel |
| ref, u | N × 3 each | External goal and applied command |
| action, torque | N × 5 × 12, N × 50 × 12 | Raw 50 Hz policy outputs and realized 500 Hz generalized actuator torques |
| physical, force | N × 5, N | Friction, added kg, inertia multiplier, motor gain, slope in radians and separate signed force in N |
| switch, fall, terminal | N each | Parameter change, physical failure and episode end including timeout |

A 100-step episode yields 85 valid 10-history, six-target windows. The first target is s[11] from s[10], using u[10]. No future action from the low-level policy enters the predictor. Predictive RMSE at each lead is pooled over windows. Overlapping windows are dependent. Results are descriptive and no window-level significance tests are performed. The 5k model has a smaller validation subset, a caveat for that comparison.

## Control tasks

Eight seconds per attempt. Draw three goals per seed and hold over [0,2), [2,6), [6,8) seconds. Forward is uniform 0.58–1.15 m/s, lateral ±0.32 m/s, yaw ±0.7 rad/s. Every method receives the exact same reference stream. Start with default physical parameters on the designated slope. Switch physics at 2 s and apply a signed world-y push for 0.1 s at 3.6 s. The nominal case has neither change nor push.

| Task | Slope (rad) | Friction | Added kg | Inertia factor | Motor gain | Push N |
|---|---|---|---|---|---|---|
| nominal | 0 | 1 | 0 | 1 | 1 | 0 |
| id | ±0.09 | 0.25–0.60 | 1.80–3.15 | 0.85–1.27 | 0.69–0.84 | 65–103 |
| shift | 0.105–0.135 | 0.26–0.49 | 3.25–4.0 | 1.32–1.47 | 0.67–0.82 | 110–165 |
| slip | same as shift | 0.19–0.34 | same | same | 0.67–0.82 | same |
| load | same as shift | 0.26–0.49 | same | same | 0.62–0.76 | same |

The last three rows are OOD combinations. The load variant tests weaker actuators under the same heavy load. All OOD rows use larger slope, payload, inertia and push than exploration. The ID label refers to parameter ranges. Its event timing, piecewise reference signal and initial nominal dynamics differ from training.

B0 uses the unmodified goal. B1 adds 0.32 times tracking error from an exponential filter with 0.35 weight on the new measurement, subtracts 0.35 times projected horizontal gravity from translation commands and attenuates the reference when tilt exceeds 0.12. B2 uses the history-free world model, B3 adds learned context, B4 averages three conditional predictions with a variance cost, and Single replaces B3's training loss by one-step prediction. All learned methods use exactly the same CEM proposals for identical random draws before refitting. B4 changes both the model aggregation and cost, so the experiment cannot separate these two effects.

## Metrics and interpretation

- At each 100 ms boundary, count a fall if the trunk up vector has vertical component below 0.55 or clearance is below 0.145 m. Completion requires surviving all 80 ticks. This proxy also catches collapses without overturning.
- For each axis calculate RMSE over 80 ticks against the external goals, imputing zero velocity after a fall. Tracking score is the square root of the time mean of squared forward error plus squared lateral error plus 0.4 times squared yaw error. This is a weighted composite of mixed units. Report each axis separately. A stopped robot incurs all commanded forward motion as error.
- Forward progress integrates measured body-forward velocity over the episode, signed and zero after termination. Net distance uses root displacement in the world xy plane. Neither is a commanded speed or a reward proxy. The forward target integral provides a common scale.
- Recovery is the first of three consecutive post-push tracking errors below 0.22 in the weighted norm, starting at the first complete interval after the push. Time is measured to the end of that first interval from force removal. Search ends before the 6 s reference switch. Conditional time omits failures. Capped time assigns 2.3 s to non-recovery, including pre-push falls. Report recovered fraction alongside times. Nominal recovery is undefined.
- Means and sample SDs use episodes. Intervals are percentile bootstrap estimates resampling paired seeds within each scenario. They quantify scenario sampling only. Binary bootstrap intervals can degenerate when all outcomes match. There is no correction for multiple comparisons. Contrasts are exploratory.
- Planner times include history assembly, encoding and all CEM rounds on one CPU thread per worker. Report pooled p50/p95 per method and scenario after warm-up, excluding simulator steps. Standalone prediction uses one CPU thread, 25 warm-ups and 500 timed calls. The simulation runs synchronously as fast as possible. Timing is a compute feasibility check, without hardware deadline enforcement.
