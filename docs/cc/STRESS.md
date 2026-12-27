# Full RoboGauge Stress verification

On 2026-12-26, **CTS100 scored 0.553935** and **MoE-CTS137 scored 0.673432**
on the full Stress grid. Independent aggregation from 2,381 seed records
matched both upstream outputs exactly, including the component summaries,
selected levels, failed searches and unrounded headline values.

| Terrain | [CTS100][cts] | [MoE-CTS137][moe] | MoE − CTS |
| --- | ---: | ---: | ---: |
| Flat | 0.664233 | 0.664211 | −0.000022 |
| Obstacle | 0.614356 | 0.826856 | +0.212500 |
| Slope backward | 0.488444 | 0.543989 | +0.055544 |
| Slope forward | 0.479900 | 0.551711 | +0.071811 |
| Stairs backward | 0.451800 | 0.764556 | +0.312756 |
| Stairs forward | 0.625722 | 0.775467 | +0.149744 |
| Wave | 0.553089 | 0.587233 | +0.034144 |
| **Benchmark** | **0.553935** | **0.673432** | **+0.119497** |

The two policies scored almost identically on flat ground. The largest
gaps were on backward stairs and obstacles. Neither policy passed level
search on either slope direction at friction 0.2. Of the 52 other searched cells, MoE
reached a higher level in 42 and the same level in 10. It reached the
level-10 ceiling in 28 cells versus five for CTS. The [cell table][csv]
gives level sums of 425 and 342. The explicit level term alone contributes
`0.09 × (425 − 342) / 63 = 0.118571` to the gap. The remaining 0.000925
includes quality at each policy's own levels, flat results and rounding.
This decomposition cannot establish a difference in tracking quality at
matched difficulty across the grid.

## Scope and score

These are local measurements of the unmodified [RoboGauge 1.1.9][upstream]
Stress pipeline with the two bundled Go2 Gym policies. The [controller audit][audit]
identifies both exports and documents the launch commands. Its earlier two-cell
profiles contribute flat and wave at friction 0.6 once per policy. The
`stress01` jobs ran the other 61 cells per policy on CPU. The top-level
[CTS100][cts] and [MoE-CTS137][moe] YAMLs cover all 63 cells each and
match the native final aggregates. Checkpoint and profile scores apply
only to their own subsets.

The [recorded environment][profile] used MuJoCo 3.2.3 and PyTorch
2.5.1+cu121 with CUDA disabled. The [local dependencies][deps] and
[study lock](../../requirements.lock) differ from the optional
[upstream runtime group](https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/pyproject.toml)
in PyTorch, Pillow and Matplotlib versions. The archived benchmark
follows the official task and scoring code. It was run locally, without
a leaderboard submission. Offline reaggregation verifies the saved results
independently of any numerical drift in new rollouts.

Each terrain has nine friction coefficients from 0.2 to 1.0 in increments
of 0.1, with zero added mass. On non-flat terrain, RoboGauge binary-searches
levels 1–10, accepting a level when at least four of seeds 0–4 reach the
target. If the search returns zero, the YAML contains a null cell and the
score includes a zero. Otherwise seeds 0–2 evaluate both maximum and
diagonal velocity goals. Flat cells skip the search.

The headline uses `mean@50`, the mean of the lower half of the quality
samples within each goal. Each sample combines the eight metrics by
weighted geometric mean. RoboGauge averages the two goals equally. For
goal average Q and selected level L, the per-seed score is Q on flat
and `0.09 × (L − 1) + 0.19 × Q` elsewhere. The pipeline rounds summaries
to four decimals at intermediate stages, averages the seeds, then averages
over frictions and finally over terrains. The output stores this number
as both `benchmark_score` and `scores.benchmark`.

### Components

These are `summary.<metric>.mean@50`, with higher values better, including
for tracking. Each metric has its own lower half and receives terrain
weighting. The headline cannot be reconstructed by averaging these columns.

| Component | CTS100 | MoE-CTS137 |
| --- | ---: | ---: |
| Linear velocity tracking | 0.5775 ± 0.2376 | 0.6930 ± 0.2415 |
| Angular velocity tracking | 0.5229 ± 0.2295 | 0.6448 ± 0.2367 |
| Joint limits | 0.6901 ± 0.2639 | 0.8088 ± 0.2564 |
| Joint power | 0.6472 ± 0.2514 | 0.7659 ± 0.2498 |
| Orientation stability | 0.6860 ± 0.2631 | 0.8054 ± 0.2550 |
| Torque smoothness | 0.6367 ± 0.2465 | 0.7551 ± 0.2493 |
| Friction margin | 0.5194 ± 0.2597 | 0.6355 ± 0.2836 |
| ZMP margin | 0.6480 ± 0.2529 | 0.7670 ± 0.2529 |

### Exceptions and warnings

Both jobs completed. Counts below include the profiles, with each event
counted once from the seed log, excluding repeated Multi messages.

| Policy and phase | Seed runs | Runs with errors | Roll errors | Invalid acceleration | Penetration resets | Unmatched contact warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CTS search | 990 | 28 | 28 | 0 | 122 | 1,025 |
| CTS evaluation | 183 | 40 | 45 | 0 | 35 | 599 |
| MoE search | 1,025 | 10 | 9 | 1 | 66 | 611 |
| MoE evaluation | 183 | 15 | 15 | 0 | 16 | 492 |

The [base pipeline][base] restarts the current goal on penetration. For
other exceptions it saves available metrics and advances to the next goal.
A seed can therefore have two roll errors. We kept all seeds, including
those with a false execution flag. Search decisions use target attainment
separately from that flag. MoE encountered one MuJoCo `mjWARN_BADQACC`
on `stairs_bd`, friction 0.9, level 9, seed 2. That trial recorded zero
success. The other four passed, followed by five passes at level 10.
The [friction metric][friction] warns when contacts exist but none match
a foot and returns 1.0 for that sample. The warning column counts messages,
which can repeat within a run. No exception or warning led to manual
rescoring.

### CPU cost

| Policy | New wall s | New CPU s | Profile wall s | Profile CPU s | Total wall s | Total CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CTS100 | 20,324.40 | 20,168.72 | 635.67 | 612.64 | 20,960.07 | 20,781.36 |
| MoE-CTS137 | 20,388.68 | 20,320.52 | 664.16 | 659.47 | 21,052.84 | 20,979.99 |

The two one-core jobs ran concurrently from 14:32:58 UTC to about
20:11:43 and 20:12:48 UTC, respectively. New costs sum the 61 checkpoint
timers per controller, including child CPU time. They exclude launcher
startup, time between cells and final aggregation. Each total adds its
[two-cell profile][profile] once, including profile process overhead.
Combined CPU cost was **11.60 core-hours**. Wall times overlap.

## How to repeat the offline check

Run from the repository root with the complete evidence under
`results/cc/gauge`. The [verifier][script] uses only NumPy and PyYAML
from the [pinned environment][deps] in addition to the standard library.
Use `--gauge /path/to/results/cc/gauge` for a separate evidence tree.
Each policy directory can contain either native `logs/` or `logs.tar.gz`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD/.cache/cf/deps:$PWD/src" \
  .venv/bin/python scripts/cc_stress_verify.py > .cache/stress-check.csv
cmp .cache/stress-check.csv results/cc/gauge/stress.csv
```

The script checks the manifests, profile hashes and times, checkpoint
arguments, seed configurations, model paths, 2 ms physics, 20 ms control,
100 ms metric sampling, noise and delay. It reaggregates each seed from
the full-precision per-goal entries in `results.yaml`, reconciles execution
flags with leaf logs, replays every search and compares native per-level,
per-cell and final outputs. It checks all three statistics (`mean`, `mean@25`,
`mean@50`) and their spreads. The spread in `robust_score` is a population
variance. Component summaries report population standard deviations.
Neither quantifies uncertainty across independent runs.

The [derived CSV][csv] lists the data source, level (blank on flat), tested
levels in search order with the number of passes out of five, the cell
score, eight terrain-weighted `mean@50` components and event counts by phase.
The verifier emits diagnostics to standard error and writes the CSV only
after both policies pass. It imports no simulator or upstream scoring code.
This is an arithmetic and coverage check from saved goal statistics. It
cannot reconstruct sensor streams or independently verify individual
physics steps. These frozen-policy simulation results are separate from
the [recovery study][protocol].

| Full output | SHA-256 |
| --- | --- |
| [CTS100][cts] | `b5d7c8a97532d122a757403817e5906e0c18a3c485dcefa697657e4c12ba6fd6` |
| [MoE-CTS137][moe] | `e65f4584d64e9c76ba521a4e0dece8a175da0661153071ad35d65596a94195db` |

[upstream]: https://github.com/wty-yy/RoboGauge/tree/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b
[base]: https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/pipeline/base_pipeline.py#L114-L125
[friction]: https://github.com/wty-yy/RoboGauge/blob/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b/robogauge/tasks/gauge/metrics/stable_metric.py#L127-L136
[profile]: ../../results/cc/gauge/profile.json
[audit]: CONTROLLERS.md
[protocol]: PROTOCOL.md
[cts]: ../../results/cc/gauge/experiments/stress01/cts100/stress_benchmark_results.yaml
[moe]: ../../results/cc/gauge/experiments/stress01/moe137/stress_benchmark_results.yaml
[csv]: ../../results/cc/gauge/stress.csv
[script]: ../../scripts/cc_stress_verify.py
[deps]: ../../configs/gauge.lock
