# LiteWorld | Counterfactual risk learning for quadruped locomotion

Does simulating several commands from the same physical state teach a frozen Go2 controller to avoid failure?

**The experiment did not establish a closed-loop improvement.** The direct counterfactual filter reached 287 of 360 goals and its conventional counterpart reached 290. Both fell 43 times. The paired difference in success was −0.83 percentage points (95% bootstrap interval −2.50 to +0.83). A gain in offline action ranking reversed when simulation costs were matched.

[Working paper](docs/cf/PAPER.md) · [12-second comparison](results/cf/comparison.mp4) · [Protocol](docs/cf/PROTOCOL.md) · [Literature review](docs/cf/RESEARCH.md) · [Data and replay](docs/cf/DATA.md) · [Experiment log](docs/cf/STATUS.md)

## What the robot learns

1. **Branch in simulation.** Restore MuJoCo integration state, frozen policy memory and the physical event schedule. Hold six different velocity commands for up to 0.6 s each. Store one shared depth and proprioception history per decision. Keep every branch of an episode in one split.
2. **Estimate consequences.** A direct model (M1) conditions on a masked command prefix. A recurrent world model (M2) rolls an 80-unit GRU forward. Both estimate motion and discrete hazards for instability, contact and falling. M3 combines their calibrated estimates and penalizes disagreement. A pairwise loss distinguishes actions with different outcomes at a shared state.
3. **Intervene at 10 Hz.** Score bounded plans against the external target, predicted progress, motion, risk and command changes. Execute the first command through a frozen 50 Hz gait. All forward simulation of alternative futures in MuJoCo is confined to data collection and oracle diagnostics.

The pilot used 504 states. The full experiment used 5,000 training, 512 validation and 640 predictive test states, each with six branches. Only 64 test states had different binary outcomes across commands. A finite oracle could avoid 21 of 123 nominal incidents. This limits what the six sampled alternatives can reveal.

![Action ranking at matched label count and matched simulator cost](results/cf/ranking.png)

At 30,000 training windows per arm, pair concordance was 64.3% for M1 and 57.1% for conventional training. At 15,456 windows and roughly 107,600 simulation ticks per arm it was 49.0% and 59.1%. Branching also changes source coverage and the distribution of commands. Both arms used branched validation for early stopping and calibration. The **unranked** ablation isolates the pairwise loss on the same data.

## Closed-loop evidence

Each controller encounters the same 120 tasks across six conditions and 20 paired seeds. The five learned conditions each repeat these tasks with three fits (131, 317, 719). The 2,760 attempts share a gait, bounds, correction authority, references, timing and termination rules. A fall or barrier contact zeroes effective progress. A goal requires crossing 4.1 m in the lane within six seconds and remaining free of falls and contacts. Latency includes depth acquisition. Fit SD is in percentage points.

| Controller | Goals / trials | Success | Fit SD | Falls | Contacts | Effective m | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen gait | 86/120 | 71.7% | — | 13 | 10 | 3.417 | 9.38 |
| V1 adaptive MPC | 91/120 | 75.8% | — | 9 | 15 | 3.383 | 30.30 |
| V1 ensemble | 91/120 | 75.8% | — | 12 | 12 | 3.383 | 64.44 |
| Depth rule | 93/120 | 77.5% | — | 18 | 6 | 3.382 | 9.39 |
| Guard | 105/120 | 87.5% | — | 12 | 1 | 3.656 | 44.91 |
| Slow control | 0/120 | 0.0% | — | 10 | 8 | 2.467 | 9.41 |
| V2-R | 106/120 | 88.3% | — | 10 | 1 | 3.724 | 51.36 |
| V2-V | 101/120 | 84.2% | — | 15 | 3 | 3.539 | 48.20 |
| M1 direct | 287/360 | 79.7% | 0.48 | 43 | 8 | 3.555 | 12.75 |
| M3 hybrid | 290/360 | 80.6% | 1.27 | 41 | 10 | 3.543 | 16.86 |
| M2 recurrent | 284/360 | 78.9% | 1.73 | 48 | 5 | 3.522 | 14.08 |
| Conventional direct | 290/360 | 80.6% | 0.48 | 43 | 8 | 3.530 | 12.63 |
| M1 unranked | 291/360 | 80.8% | 0.00 | 42 | 9 | 3.557 | 12.98 |

The [paired analysis](results/cf/internal_paired.csv) resamples seed clusters after averaging families and fits. Its intervals condition on the fitted weights. The [complete summaries](results/cf/internal_summary.csv) include tracking, intervention, work, lead times and latency. [Predictive metrics](results/cf/test_risk.csv) include calibration and average precision. Historical controllers were rerun under common bounds. Their planners still use different horizons, observations and search strategies.

Two exploratory comparisons used fresh control seeds. The [matched-cost test](results/cf/cost_paired.csv) found a +0.28 point difference in success (−2.22 to +2.78). [Replacing the risk estimate inside Guard's planner](results/cf/inside_paired.csv) gave +1.67 points (−3.33 to +6.67). [Transfer to a second CTS checkpoint](results/cf/transfer_summary.csv) used a single fixed fit.

### External evaluation

The [RoboGauge Single subset](results/cf/gauge_runs.csv) contains 36 pairs over two Go2 checkpoints, three terrains, two levels and three seed/physics settings. A zero-shot proprioceptive adapter changes only forward speed in the policy input. Official scoring retains the original goals. CTS completed 15/18 before and after intervention. MoE went from 17/18 to 16/18. Four runs in each arm returned penetration warnings. These results cover a subset of the benchmark. All evidence here is from simulation.

## Reproduce locally

The recorded machine used Ubuntu, Python 3.10, an i5-10300H and a 4 GiB GTX 1650. The internal pipeline uses MuJoCo 3.3.7 and FP32 PyTorch 2.5.1+cu121. Video rendering requires EGL, DejaVu Sans, FFmpeg with libx264 and ffprobe. Run from the repository root with uv installed.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python /usr/bin/python3 .venv
source .venv/bin/activate
uv pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python -m liteworld.cf verify
```

The verification command checks the shipped models, protocols, task pairing, bootstrap results and upstream scores offline. It also checks individual branch archives when present. To run simulation, fetch the pinned [Go2 assets](docs/UPSTREAM_LICENSE.txt) and [RoboGauge revision](https://github.com/wty-yy/RoboGauge/tree/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b). The latter uses a separate dependency directory under `.cache/cf` for its MuJoCo version.

```bash
python scripts/fetch.py
bash scripts/fetch_gauge.sh
python -m liteworld.cf all --hours 12
```

The runner reuses completed weights and trials, generates missing data and writes derived tables and media. Use a fresh working copy for regeneration. The [separate dataset archive checksum](results/cf/data_archive.sha256) covers all 769 source episodes. Extract the local data ZIP at the repository root to skip branch generation, or run `python -m liteworld.cf generate`. The `sources` stage reconstructs missing conventional trajectories from the V2 manifest.

For an **independent fit and evaluation**, run the following after fetching the assets. The first invocation trains in `.cache/cf/refit` with shared data and historical weights. Rerun to resume. The argument limits wall time in hours.

```bash
bash scripts/refit_cf.sh 12
```

[Repeated model fits](results/cf/repeat_models.csv) reproduced all 33 post-pilot model states and calibration parameters exactly on this machine. Two pilots differed by less than 0.000003 after a numerical change to the training objective. All eight [prediction table checksums](results/cf/repeat_tables.json) matched.

For individual stages use `python -m liteworld.cf STAGE` in the following order.

```text
pilot generate audit pilot-fit sources fit cost validate oracle
baselines learned transfer diagnose inside cost-control external
stats plots video verify
```

To run all integration tests in a fresh checkout, first prepare the three pilot datasets. These commands require the simulator assets.

```bash
liteworld generate --stage pilot
python -m liteworld.v2 pilot-data
python -m liteworld.cf pilot
pytest -q
```

## Repository guide

- [Implementation](src/liteworld/cf/) and [tests](tests/test_cf.py) cover simulation replay, censoring, causality, planning bounds, fallback and external goal preservation.
- [Weights](runs/cf/), [results](results/cf/) and [branch manifest](results/cf/manifest.csv) contain the evidence behind the tables. Large datasets and third-party assets stay outside version control.
- [V1 at 8536eb7](README_V1.md) and [V2 at 20c3f13](README_V2.md) document the historical adaptive and perceptive locomotion studies. Their original scores used different experimental contracts.
