# LiteWorld technical report

## Main result

A one-second interaction history helped velocity tracking under shifts inside the training ranges. Under larger combined shifts, all three paired score estimates favored history but their 95% intervals included zero. The controller did not consistently reduce failures. The most consequential negative result was on the slippery slope, where B3 improved mean tracking over the frozen policy but fell 11 times versus six.

We trained on 25,000 simulated command transitions (41.7 minutes of motion), excluding pretraining of the frozen gait controller. A held-out 3,000 transitions selected neither models nor planner settings. A separate control test used six methods × five scenarios × 30 paired seeds, producing 900 episodes. The [design record](RESEARCH.md) links the original work on multistep locomotion, local context, rapid adaptation, uncertainty and short-horizon MPC. The [protocol](PROTOCOL.md) specifies physics, control rates, objectives, seeds and metrics.

## Does better prediction lead to better control?

The primary contrast subtracts B2 (no history) from B3 (history). Negative score differences and positive travel differences favor B3. Each entry gives the paired mean and a 95% percentile interval from 10,000 seed resamples within one condition.

| Condition | Δ score | Δ forward (m) | Δ fall fraction |
|---|---:|---:|---:|
| Nominal | 0.002 [0.001, 0.004] | -0.134 [-0.154, -0.113] | 0.000 [0.000, 0.000] |
| ID | -0.010 [-0.016, -0.004] | 0.042 [-0.012, 0.094] | 0.000 [0.000, 0.000] |
| OOD slope | -0.031 [-0.071, 0.007] | 0.163 [-0.132, 0.494] | 0.000 [-0.133, 0.133] |
| OOD slip | -0.015 [-0.066, 0.040] | 0.010 [-0.539, 0.509] | 0.033 [-0.200, 0.267] |
| OOD load | -0.031 [-0.081, 0.017] | 0.121 [-0.316, 0.566] | -0.033 [-0.167, 0.100] |

Under in-range changes, the mean score fell by 5.9%. Longitudinal RMSE improved by 0.0069 m/s and yaw RMSE by 0.0120 rad/s. The interval for lateral RMSE included zero. Forward travel increased from 6.308 to 6.349 m and neither method fell. There is no evidence of achieving the better score by stopping. Against B1, the ID score difference was −0.0168 [−0.0229, −0.0117].

On nominal terrain B3 lost 0.134 m of forward travel relative to B2. Under the OOD slope perturbation, B3 recovered within the evaluation window in 25/30 trials versus 20/30 for B2. That descriptive difference coexisted with three falls for each method. [All paired contrasts](../results/final_paired.csv) include comparisons to B0, B1, Single and the ensemble.

![Tracking and failure by condition](../results/conditions.png)

## Forecast and data ablations

Each entry is a lead-specific RMSE across 2,550 overlapping test windows from 30 in-range exploration episodes. Translation is in m/s, yaw in rad/s and lead in seconds. All forecasts start from measured state and use the recorded command sequence. Closed-loop planning instead evaluates candidate commands.

| Model | Train | vx @ 0.1 | vy @ 0.1 | yaw @ 0.1 | vx @ 0.6 | vy @ 0.6 | yaw @ 0.6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B3 | 5k | 0.048 | 0.047 | 0.073 | 0.069 | 0.070 | 0.080 |
| B2 | 25k | 0.052 | 0.049 | 0.103 | 0.072 | 0.070 | 0.095 |
| B3 | 25k | 0.043 | 0.042 | 0.069 | 0.066 | 0.063 | 0.080 |
| B4 | 25k | 0.041 | 0.041 | 0.062 | 0.062 | 0.061 | 0.074 |
| Single | 25k | 0.040 | 0.041 | 0.059 | 0.144 | 0.094 | 0.134 |

![Prediction error versus planning horizon](../results/prediction.png)

B3 improved all three six-step velocity channels over B2. Increasing B3 data from 5k to 25k lowered six-step translation errors with little change in yaw. The one-step-trained model had the lowest immediate errors, but forward RMSE more than doubled relative to B3 at 0.6 s. The score contrast between B3 and Single included zero in all five control conditions. Replanning after one action can limit the effect of long-horizon errors. The experiment does not identify that mechanism. B4's forecast gains also failed to produce a conclusive paired tracking gain over B3.

## Timing and resources

| Method | Parameters | One step (ms) | Six steps (ms) | Plan (ms) | Over 100 ms | Plans |
|---|---:|---:|---:|---:|---:|---:|
| B2 | 105737 | 0.217 / 0.228 | 0.786 / 0.814 | 5.667 / 10.192 | 0 | 9788 |
| B3 | 157049 | 0.315 / 0.337 | 0.894 / 0.965 | 5.907 / 10.608 | 0 | 9692 |
| B4 | 471147 | 0.883 / 1.504 | 2.686 / 4.172 | 15.208 / 27.691 | 4 | 9699 |
| Single | 157049 | 0.316 / 0.333 | 0.893 / 0.930 | 5.927 / 10.529 | 0 | 9798 |

Values are p50 / p95 in milliseconds. Timing the planner includes the CPU history, model and CEM operations. All per-condition p95 values were below the 100 ms control period. B4 exceeded the period four times. This synchronous simulation does not certify hard real-time execution.

On the local i5-10300H and GTX 1650, the accepted generation, fitting and control loops used 557.3 s of summed wall time and 1,329.6 CPU seconds. All eight fits together took 149.5 s wall time. The final control loop took 266.9 s. Peak reported training-process RSS was 979.8 MiB and peak PyTorch allocation 137.3 MiB. The latter excludes driver and allocator overhead. Per-worker peaks are not simultaneous system totals. The [compute ledger](../results/compute.csv) excludes process startup, loading, failed preliminary physics checks, standalone prediction timing, rendering and documentation. See [status](STATUS.md) for the broader run.

## Limits

The fixed CTS policy already has short-term memory. Adding a context network gives B3 more parameters and richer observations than B2. This comparison estimates the benefit of the entire history branch, without isolating identification of mass, friction or motor gain. The physical context may also capture gait phase. Training trajectories contained no collapses. The model consequently has little evidence about impending failure under large disturbances. It uses exact simulated odometry and clearance. The ensemble shares training data and its spread is uncalibrated.

Only one initialization serves as the primary deterministic model. Intervals describe variation across episodes conditional on the fitted models, with no multiple-comparison correction. Future experiments should compare a capacity-matched current-observation model, a shuffled-history control and repeated training seeds, then test a failure objective on newly collected near-collapse episodes with a new held-out suite. No real robot or transfer test was performed.

## Per-condition measurements

Each row has 30 episodes. vx and vy are mean episode RMSE in m/s, yaw in rad/s. Score shows mean ± sample SD. Fwd and Net are signed forward travel and net horizontal displacement in metres. Falls are counts. Recovery time in seconds conditions on recovery, while the capped mean assigns 2.3 s to non-recovery. Nominal trials have no push. The [full CSV](../results/final_summary.csv) includes denominators, SDs and confidence intervals.

| Condition | Method | vx | vy | yaw | Score ± SD | Fwd | Net | Complete | Falls | Recovered | Time | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | B0 | 0.121 | 0.067 | 0.039 | 0.141 ± 0.011 | 6.067 | 4.808 | 100.0% | 0 | — | — | — |
| Nominal | B1 | 0.106 | 0.061 | 0.040 | 0.125 ± 0.016 | 6.265 | 4.926 | 100.0% | 0 | — | — | — |
| Nominal | B2 | 0.099 | 0.058 | 0.063 | 0.122 ± 0.013 | 6.423 | 4.980 | 100.0% | 0 | — | — | — |
| Nominal | B3 | 0.105 | 0.058 | 0.047 | 0.124 ± 0.013 | 6.290 | 4.951 | 100.0% | 0 | — | — | — |
| Nominal | B4 | 0.103 | 0.059 | 0.047 | 0.123 ± 0.015 | 6.327 | 4.993 | 100.0% | 0 | — | — | — |
| Nominal | Single | 0.100 | 0.059 | 0.062 | 0.124 ± 0.012 | 6.409 | 5.059 | 100.0% | 0 | — | — | — |
| ID | B0 | 0.148 | 0.087 | 0.117 | 0.190 ± 0.039 | 5.925 | 4.704 | 100.0% | 0 | 93.3% | 0.407 | 0.533 |
| ID | B1 | 0.131 | 0.082 | 0.114 | 0.174 ± 0.039 | 6.124 | 4.845 | 100.0% | 0 | 96.7% | 0.321 | 0.387 |
| ID | B2 | 0.122 | 0.087 | 0.109 | 0.167 ± 0.041 | 6.308 | 5.014 | 100.0% | 0 | 96.7% | 0.348 | 0.413 |
| ID | B3 | 0.115 | 0.083 | 0.097 | 0.157 ± 0.038 | 6.349 | 5.019 | 100.0% | 0 | 96.7% | 0.279 | 0.347 |
| ID | B4 | 0.115 | 0.079 | 0.097 | 0.154 ± 0.029 | 6.342 | 5.042 | 100.0% | 0 | 100.0% | 0.303 | 0.303 |
| ID | Single | 0.115 | 0.077 | 0.105 | 0.155 ± 0.021 | 6.361 | 5.008 | 100.0% | 0 | 100.0% | 0.287 | 0.287 |
| OOD slope | B0 | 0.289 | 0.141 | 0.187 | 0.347 ± 0.171 | 5.145 | 3.807 | 93.3% | 2 | 63.3% | 1.063 | 1.517 |
| OOD slope | B1 | 0.253 | 0.129 | 0.180 | 0.310 ± 0.167 | 5.469 | 4.156 | 93.3% | 2 | 70.0% | 0.824 | 1.267 |
| OOD slope | B2 | 0.246 | 0.139 | 0.181 | 0.309 ± 0.161 | 5.695 | 4.343 | 90.0% | 3 | 66.7% | 0.755 | 1.270 |
| OOD slope | B3 | 0.221 | 0.127 | 0.158 | 0.278 ± 0.159 | 5.857 | 4.534 | 90.0% | 3 | 83.3% | 0.688 | 0.957 |
| OOD slope | B4 | 0.227 | 0.129 | 0.149 | 0.283 ± 0.162 | 5.740 | 4.443 | 90.0% | 3 | 86.7% | 0.815 | 1.013 |
| OOD slope | Single | 0.225 | 0.124 | 0.163 | 0.282 ± 0.159 | 5.780 | 4.372 | 90.0% | 3 | 76.7% | 0.678 | 1.057 |
| OOD slip | B0 | 0.462 | 0.244 | 0.254 | 0.562 ± 0.213 | 4.288 | 3.334 | 80.0% | 6 | 16.7% | 1.220 | 2.120 |
| OOD slip | B1 | 0.459 | 0.207 | 0.252 | 0.539 ± 0.235 | 4.205 | 3.199 | 63.3% | 11 | 30.0% | 1.233 | 1.980 |
| OOD slip | B2 | 0.457 | 0.223 | 0.245 | 0.542 ± 0.224 | 4.420 | 3.340 | 66.7% | 10 | 23.3% | 1.357 | 2.080 |
| OOD slip | B3 | 0.452 | 0.200 | 0.233 | 0.527 ± 0.231 | 4.430 | 3.434 | 63.3% | 11 | 30.0% | 1.256 | 1.987 |
| OOD slip | B4 | 0.421 | 0.199 | 0.227 | 0.496 ± 0.212 | 4.580 | 3.528 | 66.7% | 10 | 36.7% | 1.155 | 1.880 |
| OOD slip | Single | 0.447 | 0.211 | 0.225 | 0.524 ± 0.240 | 4.246 | 3.337 | 70.0% | 9 | 26.7% | 1.113 | 1.983 |
| OOD load | B0 | 0.333 | 0.158 | 0.220 | 0.402 ± 0.208 | 4.835 | 3.642 | 83.3% | 5 | 40.0% | 1.058 | 1.803 |
| OOD load | B1 | 0.337 | 0.138 | 0.223 | 0.397 ± 0.220 | 4.825 | 3.620 | 73.3% | 8 | 56.7% | 0.871 | 1.490 |
| OOD load | B2 | 0.336 | 0.140 | 0.234 | 0.400 ± 0.211 | 4.990 | 3.888 | 66.7% | 10 | 46.7% | 0.650 | 1.530 |
| OOD load | B3 | 0.309 | 0.129 | 0.213 | 0.368 ± 0.229 | 5.111 | 4.074 | 70.0% | 9 | 66.7% | 0.795 | 1.297 |
| OOD load | B4 | 0.315 | 0.131 | 0.197 | 0.371 ± 0.229 | 5.113 | 4.005 | 70.0% | 9 | 63.3% | 0.621 | 1.237 |
| OOD load | Single | 0.315 | 0.140 | 0.211 | 0.376 ± 0.215 | 5.053 | 3.986 | 76.7% | 7 | 63.3% | 0.853 | 1.383 |
