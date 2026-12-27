# LiteWorld | When does a brief correction improve a frozen Go2 controller?

[Manuscript](docs/cc/PAPER.md) · [Reproduce the experiment](docs/cc/REPRODUCE.md) · [Watch the comparison](results/cc/learned.mp4) · [Paired data](results/cc/replay.zip) · [Frozen predictors](runs/cc) · [Code](src/liteworld/cc)

**Selective intervention improved CTS100, with no clear improvement on MoE-CTS137.** On 576 held-out scenario keys shared across both controllers, sustained recovery increased from 77.34% to 82.52% (+5.18 percentage points, paired 95% interval 3.94 to 6.39). The [joint criterion](results/cc/decision.json) failed because the mean change on MoE was slightly negative. The selector abstained on all 1,920 decisions in the unperturbed test. All measurements are in simulation.

| Test | Frozen | Selective GRU | Change in percentage points [95% interval] |
|---|---:|---:|---:|
| CTS100 | 68.23% | 78.88% | +10.65 [8.22, 13.02] |
| MoE-CTS137 | 86.46% | 86.17% | −0.29 [−0.87, 0.29] |
| Faster commands, pooled | 66.49% | 70.95% | +4.46 [3.41, 5.44] |
| Unperturbed, pooled | 100% | 100% | Zero harms in 160 keys, upper bound 1.855% |

![Paired changes in sustained recovery](results/cc/effects.png)

## What the comparisons show

- **Authority.** Branching from the same physical state and policy history revealed useful command, joint and feedback corrections. Temporary switching missed the [validation threshold](results/cc/authority.json). The [CTS](results/cc/cts_diagnostic.mp4) and [MoE](results/cc/moe_diagnostic.mp4) films illustrate hindsight choices from the full validation bank.
- **Selection.** On MoE, 48 first decisions had a successful alternative to nominal failure. Across three fits the conservative rule saved four of 144 repeated opportunities. The [abstention analysis](results/cc/attrition.csv) locates losses in prediction, risk filtering and the margin.
- **Trade-off.** The selective GRU intervened at 9.68% of eligible decisions at ordinary speeds versus 75.39% for candidate risk. The risk rule recovered more often at higher speed. Gains depended strongly on motor loss and payload on CTS. The experiment does not establish general improvement, hardware safety or an advantage from explicit controller identity.

## Evidence and reproducibility

The [release guide](docs/cc/REPRODUCE.md) covers the local CPU replay, pinned Go2 assets and optional independent training. To verify saved decisions in the prepared environment, run from the repository root.

```bash
source .venv/bin/activate
export LW_CC_ROOT="$PWD" PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c results/cc/replay.sha256
python scripts/cc_replay.py unpack
python scripts/cc_verify_fit.py
python scripts/cc_replay.py verify
```

A successful verification reports `Improvement gate passed = False`. That is the observed scientific verdict. The test checks that this verdict can be reproduced.

| Question | Evidence |
|---|---|
| Which controller files and official scores? | [Controller audit](docs/cc/CONTROLLERS.md) · [Full RoboGauge Stress and components](docs/cc/STRESS.md) · [126 cells](results/cc/gauge/stress.csv) |
| What was specified before testing? | [Protocol](docs/cc/PROTOCOL.md) · [Schedule](docs/cc/SCHEDULE.md) · [Contrasts](docs/cc/CONTRASTS.md) · [Fits](docs/cc/FITS.md) · [Amendment](docs/cc/AMENDMENTS.md) |
| What are the methods and limitations? | [Literature review](docs/cc/RESEARCH.md) · [Physics](docs/cc/PHYSICS.md) · [Learning](docs/cc/LEARNING.md) · [Statistics](docs/cc/STATS.md) · [Independent review](docs/cc/REVIEW.md) · [Response](docs/cc/RESPONSE.md) |
| How do methods compare? | [Summary](results/cc/summary.csv) · [Intervals](results/cc/intervals.json) · [Paired contrasts](results/cc/contrasts.csv) · [By family](results/cc/families.csv) · [By seed](results/cc/seed.csv) · [By failure time](results/cc/timing.csv) |
| Can I audit a decision? | [Deployment](results/cc/deployment.json) · [Fit audit](docs/cc/FIT_AUDIT.md) · [Live replays](results/cc/replay_check.csv) · [Clip selection](results/cc/learned_clips.csv) · [Experiment registry](results/cc/registry.jsonl) |

The official Stress scores of **0.553935 for CTS100** and **0.673432 for MoE-CTS137** are for the frozen baselines. The scheduled intervention experiment uses a separate endpoint and simulator setup.

## Earlier studies

[V5 feedback recovery, Guard and V2-R](README_V5.md) · [V4 recoverability and acquisition](README_V4.md) · [V3 counterfactual risk](README_V3.md) · [V2 visual prediction](README_V2.md) · [V1 adaptive dynamics](README_V1.md). Each retains its own evaluation contract and experimental evidence.
