# LiteWorld V2 technical report

## What changed

The [V1 audit](../../results/v2/audit.txt) found no falls in training. In historical OOD trials, clearance dropped below threshold on all 23 B3 falls, including 11 before the scheduled push. We therefore separated two problems. Can the robot anticipate visible obstructions? Can it infer hidden support loss quickly enough to stay upright?

We kept the Go2 joint policy frozen. Every 100 ms a learned model fuses one second of actions and proprioception with three egocentric depth frames. It rolls a recurrent state forward for eight commands and predicts body motion, a coarse depth grid with upper-strip minima, and hazards for instability, fall and barrier contact. Weighted first-event supervision, train-only normalization, physical and geometric regression, and validation calibration keep the targets observable and testable. CEM searches for a fast, stable path. The risk variant adds calibrated expected severity, marginal Bernoulli CVaR and a predictive variance term. See [architecture and sources](RESEARCH.md) and [protocol, thresholds and seeds](PROTOCOL.md).

The [dataset](../../results/v2/full_audit.json) contains 100,052 training transitions across 1,940 trajectories, with 519 falls and 396 trajectories with contact. Validation and forecast test contain 5,035 transitions each across 95 and 101 separate trajectories. Exploration deliberately oversamples risk. The final navigation benchmark uses different episodes and fixed external velocity targets. It includes held-out combinations and extrapolation, with some overlap in parameter ranges.

## Choosing a temporal encoder

The 5,005-transition pilot used 256-window batches and the same forecast decoder. Each row corresponds to one fit. Loss includes state, hazard and geometry errors on validation. CPU time covers one encoding plus eight imagined steps. GPU peaks include the pilot cache.

| Encoder | Parameters | Validation loss ↓ | CPU p95 ms | GPU MiB | Selection cost ↓ |
|---|---:|---:|---:|---:|---:|
| [GRU, 6 ticks](../../results/v2/pilot_gru6.json) | 218,247 | 0.744 | 2.55 | 197 | 0.761 |
| [GRU, 10 ticks](../../results/v2/pilot_gru10.json) | 218,247 | 0.738 | 2.97 | 202 | 0.758 |
| [Transformer, 10 ticks](../../results/v2/pilot_attention10.json) | 238,119 | 0.769 | 5.49 | 207 | 0.801 |
| [Gaussian recurrent filter, 10 ticks](../../results/v2/pilot_rssm10.json) | 216,199 | 0.743 | 6.77 | 209 | 0.786 |

The ten-tick GRU gave the lowest resource-adjusted score, narrowly ahead of the shorter history. The filter reduced validation hazard loss (0.162 versus 0.166 for the selected GRU) at over twice its inference cost. These small pilot differences warrant caution about generalizing the ranking.

## Predictive evidence

The [forecast test](../../results/v2/test_forecast.csv) has 4,559 valid starts and 4,328 observed targets at 0.8 s. Physical errors condition on the executed command sequence. Event forecasts hold the current command fixed. The [first-event analysis](../../results/v2/test_first_event.csv) removes decisions after an earlier event of the same type. Those windows matter. Including repeated contact increases visual contact average precision (AP) from 0.781 to 0.920.

| Training condition | Forward RMSE at 0.1 s | At 0.8 s | Contact AP | Fall AP |
|---|---:|---:|---:|---:|
| 5k visual pilot | 0.083 | 0.164 | 0.632 | 0.289 |
| 25k visual | 0.077 | 0.148 | 0.787 | 0.489 |
| 25k current observation only | 0.073 | 0.145 | 0.777 | 0.476 |
| 25k one-step loss | 0.076 | 0.278 | 0.232 | 0.452 |
| 25k without geometry loss | 0.073 | 0.154 | 0.754 | 0.535 |
| 100k proprioceptive P | 0.076 | 0.186 | 0.143 | 0.566 |
| 100k visual V | 0.069 | 0.134 | 0.781 | 0.455 |
| V with mismatched images | 0.136 | 0.345 | 0.050 | 0.432 |

Forward RMSE is in m/s. Multistep supervision produced the clearest gain at long leads. The current observation already contains the last action and command. Removing longer history had little cost on these metrics. Geometry supervision modestly helped contact AP at 25k but hurt fall AP. Scaling from 25k to 100k improved speed prediction while contact AP plateaued. We stopped at 100k to preserve a single held-out comparison. Pilot and full training use different update budgets.

Mismatching images also raised spatial depth RMSE from 0.473 to 0.938 m at 0.8 s. This sensitivity and the contact ranking support use of visual information. They give no guarantee that every latent dimension is informative.

![Forecast ablations](../../results/v2/forecasts.png)

### Does the latent state encode changing dynamics?

[Ridge probes](../../results/v2/probes.csv) fitted on the 25k training subset decode friction, load and motor factor from V with test R² of 0.653, 0.661 and 0.841 at 0.5–1.0 s after a switch. The corresponding current sensor vector scores 0.454, 0.442 and 0.753. P scores 0.663, 0.669 and 0.858. Inertia remains unresolved (V R² −0.071). Several hard conditions are correlated, so these probes cannot establish independent identification.

V's [weighted one-step velocity error](../../results/v2/test_adaptation.csv) rose from 0.096 before the switch to 0.186 at 0.3–0.6 s, then dropped to 0.128 at 1–1.5 s. Later windows exclude some early failures. In control, V2-R satisfied the stability and tracking criterion before the push in 89.2% of attempts versus 92.5% for B3. Mean capped recovery times were 0.303 and 0.259 s. We found no faster behavioral adaptation overall.

## Paired control experiment

We fixed six course families, nine methods and 20 seeds before running [1,080 trials](../../results/v2/final_episodes.csv). Success requires a 4.1 m goal within 6 s with no fall or barrier contact throughout the episode. Misses cost the full six seconds. Falls and contacts zero effective progress. The original B3 and B4 retain smaller lateral corrections and a shorter horizon. Attribution relies on the within-V2 comparisons. See the [complete table](../../README.md) and [per-course statistics](../../results/v2/final_summary.csv).

| V2-R minus comparator | Success difference, pp | Fall difference, pp | Effective progress difference, m |
|---|---:|---:|---:|
| B3 | +19.2 [15.0, 23.3] | +2.5 [−2.5, 7.5] | +0.82 [0.68, 0.99] |
| B4 | +20.8 [15.8, 26.7] | +5.8 [1.7, 10.0] | +0.69 [0.52, 0.85] |
| Depth | +4.2 [0.0, 9.2] | −0.8 [−5.0, 3.3] | +0.04 [−0.09, 0.18] |
| Guard | −1.7 [−4.2, 0.0] | +1.7 [−1.7, 5.0] | −0.07 [−0.17, 0.00] |
| V2-V | 0.0 [−4.2, 3.3] | 0.0 [−4.2, 4.2] | +0.03 [−0.07, 0.14] |

[Paired 95% intervals](../../results/v2/final_paired.csv) use 10,000 resamples of 20 seed clusters with all six courses kept together. They describe task variation for fixed learned models. One training seed and multiple unadjusted comparisons limit inference.

![Paired controller contrasts](../../results/v2/paired.png)

**The largest gain came from measured geometry.** Depth, Guard, V2-V and V2-R each cleared 20/20 isolated barriers. B0, B3 and B4 cleared none. Removing this course as a descriptive sensitivity check leaves V2-R at 81/100 and B3 at 78/100. Guard attained the highest observed overall success (103/120), with only one contact. Adding learned vision to Guard gave 101 successes. Adding risk maintained 101 but increased contacts from two to six.

**Poor support remains the limiting case.** V2-R reached 18/20 traction goals versus 19/20 for B3. On the combined course V2-R reached only 3/20, fell in 15 and touched a barrier in six. Some attempts have both events. V2-R spent 10.7% of the pooled time unstable, compared with 9.8% for B3. Better aggregate tracking coexists with worse stability on difficult terrain.

## Why accurate forecasts did not ensure avoidance

| First event, visual model | Positive / eligible | Precision | Recall | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Instability | 368 / 3,997 | 0.758 | 0.443 | 0.0484 | 0.0125 |
| Fall | 264 / 4,559 | 0.711 | 0.261 | 0.0418 | 0.0195 |
| Contact | 192 / 4,053 | 0.733 | 0.672 | 0.0209 | 0.0100 |

Thresholds were fixed on validation. Small ten-bin calibration errors can coexist with missed rare events. Overlapping windows are descriptive. On [30 independent validation starts](../../results/v2/branches.csv) we replayed three fixed lateral commands per start for 0.8 s. Straight motion touched the barrier 25 times. Choosing minimum predicted contact risk touched it ten times and avoided contact in 18/23 cases where outcomes differed. The planner never queried these interventions.

A [post hoc analysis](../../results/v2/final_policy_risk.csv) used logged plan probabilities and realized events after replanning. Only seven of 17 V2-R falls had an alert at least 0.3 s ahead. Seven had none in the preceding 0.8 s. RiskOnly warned at least 0.3 s ahead of 29 of its 31 contacts yet cleared just two isolated barriers. Anticipation alone was insufficient. The short horizon and tradeoff against tracking can leave too little room for a detour. The geometric guard projects lateral continuation beyond the prediction horizon. Its effect also includes a proposal and a direction preference, so these trials cannot isolate the footprint cost alone.

## Local compute and scope

The [local machine](../../results/hardware.txt) used an i5-10300H, GTX 1650 4 GiB and driver 535.309.01 with PyTorch 2.5.1+cu121 and MuJoCo 3.3.7. No remote compute was used.

- [Sensor profile](../../results/v2/camera.json) measured 6,720 physics steps/s and median depth acquisition costs of 1.22, 1.82 and 2.58 ms at 64, 80 and 96 pixels per side. The automatic cost limit selected 80. Three CPU workers expanded and audited the dataset in 366 s after the pilot. Compressed data occupied 377 MB.
- [CUDA profiling](../../results/v2/profile.json) selected 512 samples, 29.1 ms per batch, 0.79 ms to gather cached inputs and 17,591 windows/s. Doubling the batch gained less than 8%. The full cache loaded in 12.4 s.
- [V](../../results/v2/V.json) has 218,247 parameters. Its FP32 fit took 64.0 s, retaining epoch 7 of 12. [P](../../results/v2/P.json) took 21.8 s. Mean sampled GPU utilization for V was 90.2%, with 933 MiB peak tensor allocation, 2,133 MiB peak total device usage and 77 °C maximum sampled temperature. The full data generation and control runs dominated elapsed time.
- CPU inference for a single visual rollout measured 2.19/2.90 ms p50/p95. [V2-R decisions](../../results/v2/final_pooled.csv) took 12.95/20.49 ms, plus separate p95 camera cost of 3.31 ms. No timed planner call exceeded 100 ms. [Final trials](../../results/v2/final_time.json) used 380.6 s wall time and 1,134.9 worker CPU seconds. This measures local throughput without a hardware deadline guarantee.

For this benchmark, Guard is the simplest high-scoring model-based controller. The learned visual model is useful for predicting motion and first contact. The results do not establish a safety benefit from its risk penalty. Clean depth, ideal odometry, simple obstacles, fixed gait authority and short routes limit transfer. The next discriminating experiment would collect more paired avoidance and recovery interventions around the support boundary and test a longer detour horizon on fresh seeds. No physical robot was tested.
