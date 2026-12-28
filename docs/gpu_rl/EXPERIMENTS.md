# Go2 campaign · 512 worlds

At 10,010,624 transitions each, uniform and diverse resets both achieved 59/64 validation successes. Success-guided sampling (SGS) achieved 61/64 and earned the extension to 30,015,488 transitions. The final validation score was 64/64. See the [validation series](../../results/gpu_rl/validation.csv). The three runs used one seed and collected 50,036,736 transitions in total, excluding the earlier pilot.

## Native MuJoCo evaluation

| Controller | Training transitions | Success / 25 | Falls | Mean tracking error (m/s) |
|---|---:|---:|---:|---:|
| CTS100 | — | 23 | 2 | 0.265 |
| MoE-CTS137 | — | 22 | 3 | 0.240 |
| Level feedback | — | 21 | 4 | 0.254 |
| [Uniform](../../results/gpu_rl/go2v1-uniform/native.json) | 10,010,624 | 23 | 2 | 0.248 |
| [Diverse](../../results/gpu_rl/go2v1-diverse/native.json) | 10,010,624 | 23 | 1 | 0.258 |
| [SGS, validation-selected](../../results/gpu_rl/go2v1-sgs/native.json) | 29,491,200 | 24 | 1 | 0.212 |
| SGS, final | 30,015,488 | 24 | 1 | 0.214 |

The [synchronized video](../../media/go2-go2v1-sgs.mp4) uses the final checkpoint. The validation-selected checkpoint reduced mean tracking error by 19.8% relative to CTS100 on this panel. One additional recovery in 25 cases does not establish generalization. SGS received extra training, so the native comparison cannot isolate the effect of the sampler. The extension replaced the earlier SGS native report. A robot can avoid a fall and still miss the tracking threshold.

## Pilot · SGS · 256 worlds

The first four PPO updates produced 32,768 transitions. A checkpoint restart added 16 updates to reach 163,840. The resumed segment completed 768 episodes and averaged 3,490 transitions/s up to its last optimizer step. Final evaluation time is outside that rate. The actor and critic final-layer weight changes in this segment had norms 0.175 and 0.579. The final approximate KL was 0.00857. See [metrics](../../results/gpu_rl/pilot/metrics.jsonl).

The [initial native panel](../../results/gpu_rl/pilot/initial20.json) scored CTS 20/20 and the final pilot 19/20. We added five higher-stress conditions and reran the entire batch. This changed batch size and the outcome of a borderline case. The two panels overlap and must not be pooled.

| Controller | Success / 25 | Falls | Mean tracking error m/s |
|---|---:|---:|---:|
| CTS100 | 23 | 2 | 0.265 |
| MoE-CTS137 | 22 | 3 | 0.240 |
| Bounded level feedback | 21 | 4 | 0.254 |
| Initial residual | 23 | 2 | 0.265 |
| 32,768 | 22 | 3 | 0.267 |
| 163,840 | 23 | 2 | 0.259 |

[Case-level data](../../results/gpu_rl/pilot/native.json) include batch inference latency, distance, energy and sampled actuator torque. Saturation refers to normalized residual commands. Settling is the first passing 25-tick window measured from tick 95 for successful cases. Speed above 0.85 m/s is outside the training range. This is one seed and a small diagnostic panel. Recovery improvement is unproven.

The [video](../../media/go2-pilot.mp4) shows synchronized native replays. Its intermediate checkpoint comes from the original shorter run. It is not halfway through the resumed experiment. The pilot used milder validation than the subsequent queue.
