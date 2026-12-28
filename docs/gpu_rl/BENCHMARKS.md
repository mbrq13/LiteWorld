# GTX 1650 laptop · 4 GiB

Driver 535.309.01, SM 7.5, Torch 2.5.1+cu121, Warp 1.12.0, MuJoCo Warp 3.5.0.2 with MuJoCo 3.5.0. Graph conditional nodes disabled. CPU reference 3.3.7. Results are for this laptop and current desktop load.

| Worlds | Median transitions/s | Device used MiB |
|---:|---:|---:|
|8|183.3|311|
|16|359.6|311|
|32|699.4|311|
|64|1324.8|311|
|128|2341.8|313|
|256|3860.7|345|
|512|5808.5|411|

[Raw repeats](../../results/gpu_rl/benchmark.json) cover 16 warmup and 3 × 48 timed ticks per world with CTS, a small neural residual, PD, reward and reset handling. Each transition contains ten physical substeps. This benchmark excludes backpropagation and validation. The selector maximizes median throughput subject to memory and mean height checks. It tunes world count only. The [historical open-loop trace](../research/BACKENDS.md) uses different inputs and excludes feedback.

[Paired check](../../results/gpu_rl/parity.json) compares ten independent CTS trajectories for 150 decisions. Fall and success flags agreed on all ten. Mean absolute qpos discrepancy increased from 5.94e−8 over five ticks to 0.00966 over 150, qvel to 0.159 and torque to 0.389. The tracking error discrepancy averaged 0.00599 m/s. qpos and qvel mix coordinate types. These results support retaining native evaluation and do not imply interchangeability.

The first run compiled kernels for several minutes. Cached warmup is different. No FP16, solver reduction or contact pruning result is claimed.
