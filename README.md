# LiteWorld | Recoverability-Aware Active Counterfactual Learning for Quadrupedal Locomotion

**When can a different command still save the robot?** This study uses a frozen Go2 gait, MuJoCo and an existing action-conditioned risk predictor to measure how much intervention time matters and which simulated branches are worth collecting.

[Working paper](docs/recovery/PAPER.md) · [Protocol](docs/recovery/PROTOCOL.md) · [Reproduce](docs/recovery/REPRODUCE.md) · [RoboGauge by terrain](docs/recovery/ROBOGAUGE.md) · [Study log](docs/recovery/STATUS.md)

## Main result

At identical incremental physics and optimization budgets, model-guided acquisition found **164 states with contrasting outcomes**, versus 62 with uniform sampling and 138 with event-focused sampling. Only 65 of those 164 offered a way to rescue a failing Guard plan. Event-focused sampling found 69 such opportunities. The active method did not improve action ranking or closed-loop success.

| System | Goals / attempts | Success | Falls | Effective progress |
|---|---:|---:|---:|---:|
| Guard | 22/60 | 36.7% | 35 | 1.639 m |
| V2-R | 23/60 | 38.3% | 34 | 1.708 m |
| Frozen V3 direct model in Guard CEM | 58/180 | 32.2% | 114 | 1.435 m |
| Uniform acquisition | 53/180 | 29.4% | 117 | 1.409 m |
| Event-focused acquisition | 52/180 | 28.9% | 112 | 1.460 m |
| Active acquisition | 51/180 | 28.3% | 116 | 1.401 m |

Every system encountered 60 fresh tasks. Each learned overlay used three fitted models. Active minus V2-R success was −10.0 percentage points (paired 95% interval −21.7 to +1.1). [Full results](results/recovery/summary.csv) and [paired contrasts](results/recovery/paired.csv) report the three terrain families separately. Unsuccessful attempts cost the full horizon. Contact and fall zero effective progress.

## Replaying the failures

Of 123 nominal V3 incident windows, 67 came after a previous barrier contact. Of the 56 remaining windows, a simulated search found one progress-preserving save with 100 ms warning and 40 at one second. The shaded interval resamples entire source episodes. The right panel fixes the same 19 sources at all leads.

![Recoverability versus lead time for three intervention strategies](results/recovery/lead.png)

- [Replay and incident audit](results/recovery/incidents.csv) distinguishes threshold crossings from irreversible falls. All 33 first falls crossed the height threshold. Seven ended a one-second continuation with three stable ticks and no barrier contact.
- [Independent feasibility gate](results/recovery/gate.json) found 31 local saves in 46 development incidents. Only this gate informed the decision to pursue command-level acquisition.
- [Whole-route search](results/recovery/envelope.csv) found at least one successful trajectory in 37/60 tasks across 20 sampled policies and fits per task. All sampled options fell on 16/20 support-loss scenes. This is a finite hindsight envelope.
- A [separate low-level experiment](docs/recovery/RESIDUAL.md) tested bounded joint target corrections. Guard and the residual each achieved 17/60 goals on fresh seeds. The residual increased barrier contacts from two to six.

## Implementation and reproduction

The [recovery package](src/liteworld/recovery/) reuses the V3 direct network and loss. Each data policy selects five decisions per source and four six-tick proposals per decision. Full acquisition costs 1,573,050 MuJoCo steps per arm, including the shared roll-in. [Stored fits](runs/recovery/) and [prediction metrics](results/recovery/predict.csv) cover partial and full budgets. [Independent refits](results/recovery/repeat.csv) matched all 18 selected model states and calibration parameters on the original GTX 1650.

Use Linux, Python 3.10, uv and the locked PyTorch environment. Verification runs on CPU from the released evidence.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python /usr/bin/python3 .venv
source .venv/bin/activate
uv pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python -m liteworld.recovery verify
```

For simulation, fetch the pinned [upstream gait and meshes](docs/UPSTREAM_LICENSE.txt). The separate [data ZIP](results/recovery/data_archive.sha256) contains both the historical V3 branches and all 320 recovery sources. Extract it at the repository root or generate the data locally. Use the isolated runner to retrain on CUDA and execute every experiment.

```bash
python scripts/fetch.py
python -m liteworld.cf generate
bash scripts/refit_recovery.sh 24
pytest -q tests/test_recovery.py
```

See the [stage guide and dataset schema](docs/recovery/REPRODUCE.md). The [prior study](README_V3.md) contains the counterfactual training methods and external benchmark instructions. [V2](README_V2.md) and [V1](README_V1.md) retain the visual and adaptive locomotion experiments. All results concern simulation.
