# LiteWorld

## GPU residual locomotion · development

A Go2 takes 12 joint corrections from PPO at 50 Hz while MuJoCo Warp advances 512 independent worlds at a 2 ms timestep. The GTX 1650 ran 5,809 control transitions/s in the rollout benchmark. The campaign collected **50,036,736 transitions** across three reset strategies.

In 25 matched native MuJoCo cases, the validation-selected SGS checkpoint recovered in **24/25** versus **23/25** for frozen CTS100. Mean tracking error was 0.212 versus 0.265 m/s. This single-seed comparison is exploratory.

[Watch the synchronized replay](media/go2-go2v1-sgs.mp4) · [Results and limitations](docs/gpu_rl/EXPERIMENTS.md) · [Run locally](docs/gpu_rl/REPRODUCE.md) · [Campaign status](docs/gpu_rl/STATUS.md)

## Earlier experiments

**Conservative Counterfactual Policy Improvement for Quadrupedal Locomotion**

Can a 0.30-second correction help a quadruped recover once its original controller takes over again? LiteWorld tests this question with two frozen Unitree Go2 controllers in MuJoCo. Recovery improved on **CTS100**. The experiment found **no clear improvement on MoE-CTS137**, so the prespecified cross-controller criterion failed.

[Technical report v0 (PDF)](paper/liteworld_report_v0.pdf) · [Comparison video (55 s, MP4)][film] · [Reproduce](docs/cc/INSTALL.md) · [Scientific review](docs/cc/SCIENTIFIC_REVIEW.md)

[![Synchronized MuJoCo simulation of CTS100 alone and with LiteWorld under a 50% loss of motor gain](media/preview.gif)][film]

*Both robots lose half their motor gain at 1.58 s. On the right, LiteWorld commands a 0.30 s crouch. The robot on the left drops below the 0.16 m height limit. The [full comparison][film] also shows a tracking recovery, nominal walking and a case where the intervention causes a fall. All four MuJoCo trials play at half speed. [Case selection and measurements](docs/cc/DEMO.md).*

[film]: https://raw.githubusercontent.com/mbrq13/LiteWorld/main/media/comparison.mp4

## Counterfactual reset sampling

A local follow-up tested whether querying states with action-sensitive outcomes improves a learned stopping rule. At matched physical-step caps, the sensitivity sampler acquired more discordant labels. Validation recovery differed by −0.13 percentage points from uniform acquisition (95% CI −1.69 to +1.30). The three calibration designs also missed the prespecified margin above the strongest fixed intervention. The final test sets remain reserved.

[Technical report](paper/crs_report_v0.pdf) · [Experiments](docs/research/EXPERIMENTS.md) · [Reproduce](docs/research/REPRODUCE.md) · [MuJoCo clip](media/crs_duration.mp4)

## Follow-up campaign

The follow-up found substantial hindsight recovery opportunity under capped actuation, but the learned selector did not meet the competitive validation gate. Across 128 independent perturbation keys and three fits, the selected paired learner improved on frozen control by **0.78 percentage points** [−0.65, 2.34] and trailed the selected candidate-risk control by **1.30 points** [−3.52, 0.78]. The final test sets remain reserved.

In a separate 32-key sustained-force experiment, moving the probe from tick 90 to 82 increased MoE-CTS137 hindsight recovery by **12.5 points** [3.1, 25.0], with only four discordant keys. The oracle uses future outcomes. The early-force learned selector and continuous residual baseline produced no clear recovery gain.

[Follow-up technical report v0](paper/cda_report_v0.pdf) · [Reproduce](docs/cda/REPRODUCE.md) · [Literature matrix](docs/cda/literature.md) · [Research decisions](docs/cda/DECISIONS.md) · [Results and registry](results/cda) · [Checkpoints](results/cda/checkpoints.zip)

[![Synchronized development replay of MoE-CTS137 and a scheduled extension correction](media/cda_preview.gif)](media/cda_development.mp4)

The development example shows one 0.30 s correction under 60% motor gain loss. Run `python -m liteworld.campaign.demo` for the headless replay and add `--viewer` for interactive MuJoCo. The native RoboGauge scores and the original results below retain their original evaluation settings.

## Method

At a scheduled probe, the simulator restores the same physical state and actor memory for every candidate. It measures the utility of each maneuver relative to abstaining, with the frozen gait continuing to the endpoint. The predictor sees ten observations and the controller identity. At deployment it can choose a command edit, a joint offset, a feedback maneuver or no action.

![Matched simulation branches provide training targets. A recurrent gain predictor and separate risk model select or reject interventions.](paper/figures/method.png)

A correction must clear both a risk filter and a calibrated gain margin. The second decision uses the history produced by the first. A fixed clock supplies the probes. The study does not evaluate event detection or provide a safety guarantee.

## Internal recovery benchmark

Success requires survival and sustained tracking of the original command during the final 0.50 s. Each key fixes the command, disturbance onset and bearing for both controllers. The analysis averages three fitted seeds within key and resamples whole keys within each disturbance family.

| Evaluation | Keys | Frozen | LiteWorld | Change in percentage points [95% interval] |
|---|---:|---:|---:|---:|
| CTS100 | 576 | 68.23% | 78.88% | +10.65 [8.22, 13.02] |
| MoE-CTS137 | 576 | 86.46% | 86.17% | −0.29 [−0.87, 0.29] |
| **Main average** | **576** | **77.34%** | **82.52%** | **+5.18 [3.94, 6.39]** |
| Higher speed, pooled | 288 | 66.49% | 70.95% | +4.46 [3.41, 5.44] |
| Unperturbed, pooled | 160 | 100% | 100% | 0 observed |

![Paired recovery changes by speed, controller and disturbance, with key-bootstrap intervals](paper/figures/effects.png)

[Vector figure](paper/figures/effects.pdf) · [600 dpi preview](paper/figures/effects.png) · [Standalone plotting script](scripts/cc_forest.py)

The pooled estimate exceeded five points but the [joint criterion](results/cc/decision.json) also required nonnegative mean change on each controller. Motor degradation and payload on CTS100 accounted for 172 of the 179 net additional successes across repeated fits. Trials with reduced friction or a floor drop were already at ceiling. Intervals condition on the trained models.

The selector abstained on **all 1,920 nominal decisions** across 160 keys, two controllers, three fits and two probes. The one-sided 95% upper bound for any success lost per nominal key is 1.855%. On the main test LiteWorld acted on 9.68% of eligible decisions. [Minimizing predicted risk](results/cc/selective_vs_risk.csv) acted on 75.39% and achieved higher recovery at faster commands.

[Summary](results/cc/summary.csv) · [Paired intervals](results/cc/intervals.json) · [By disturbance](results/cc/families.csv) · [Ablations](results/cc/contrasts.csv) · [Held-out decisions](results/cc/id_choices.json)

### Separate RoboGauge evaluation

Local runs of the official RoboGauge 1.1.9 Stress protocol scored **0.5539349206349206 for CTS100** and **0.6734317460317462 for MoE-CTS137**. These scores cover the frozen controllers only. No LiteWorld Stress score was measured. The upstream protocol uses a separate simulator configuration, noise, delay, goal logic and difficulty search. See the [126 cells](results/cc/gauge/stress.csv), [exact exports](docs/cc/CONTROLLERS.md) and [runtime differences](docs/cc/STRESS.md).

## Quick start

Linux x86-64, Python 3.10, [uv](https://docs.astral.sh/uv/), Git, curl, tar and OpenGL runtime libraries. The pretrained controller check runs on CPU without a display.

```bash
git clone https://github.com/mbrq13/LiteWorld.git
cd LiteWorld
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements-cpu.lock
uv pip install --no-deps -e .
export LW_CC_ROOT="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash scripts/fetch_gauge.sh --assets-only
python -m liteworld.cc.demo --check
```

The fetcher verifies the upstream controller and robot files. The [selector weights](runs/cc) ship with the [deployment hashes](results/cc/deployment.json). Each demo trial executes both controllers in live MuJoCo and checks actions and endpoint metrics against the recorded branches.

```bash
# Desktop with FFplay
python -m liteworld.cc.demo --interactive

# Regenerate the paper frames, video and preview with EGL and FFmpeg
MUJOCO_GL=egl python -m liteworld.cc.demo --export
```

## Reproduce the study

From the repository root in the same environment, run the offline checks. No retraining is needed.

```bash
sha256sum -c results/cc/replay.sha256
python scripts/cc_replay.py unpack
python scripts/cc_verify_fit.py
python scripts/cc_replay.py verify
python scripts/cc_release_audit.py > /tmp/liteworld-effects.csv
MPLBACKEND=Agg python scripts/cc_paper.py
```

A matching replay prints `Improvement gate passed = False`. This is the recorded scientific verdict. The independent audit reconstructs the estimates from the archived branches and choices. The figure script uses these results and the included MuJoCo frames.

| Resource | Contents |
|---|---|
| [Installation and tests](docs/cc/INSTALL.md) | CPU setup, data provenance, checksums, historical datasets and tests |
| [Full reproduction](docs/cc/REPRODUCE.md) | Simulation, branch collection, GPU refitting and evaluation |
| [Study design](docs/cc/PROTOCOL.md) | [Schedule](docs/cc/SCHEDULE.md), [contrasts](docs/cc/CONTRASTS.md), [fit plan](docs/cc/FITS.md) and [amendment](docs/cc/AMENDMENTS.md) |
| [Implementation](src/liteworld/cc) | [Physics](docs/cc/PHYSICS.md), [learning](docs/cc/LEARNING.md), [inference](src/liteworld/cc/deploy.py) and [paired statistics](docs/cc/STATS.md) |
| [Evidence](results/cc) | [Replay archive](results/cc/replay.zip), [fit audit](docs/cc/FIT_AUDIT.md) and [experiment registry](results/cc/registry.jsonl) |
| [Report source](paper) | [Figure regeneration and LaTeX build](paper/README.md) |
| Prior studies | [V1](README_V1.md) · [V2](README_V2.md) · [V3](README_V3.md) · [V4](README_V4.md) · [V5](README_V5.md) |

## Limitations

The main results concern two related gaits, scheduled disturbances, clean sensing and short trials with inactive motor limits. Only commanded speed changes in the higher-speed test. Hindsight choices depend on the scoring horizon. The study keeps the continuation policy fixed and finds no consistent independent benefit from explicit controller identity. Extreme previous actions after failure compressed the selector's training inputs. The effect of changing normalization is unknown. No hardware tests were conducted.

## Citation

Independent technical report, version 0. This work has not undergone peer review.

```bibtex
@misc{liteworld2026,
  author = {Mitshell Ramos},
  title = {{LiteWorld}: Conservative Counterfactual Policy Improvement for Quadrupedal Locomotion},
  year = {2026},
  howpublished = {Independent technical report, version 0},
  url = {https://github.com/mbrq13/LiteWorld/releases/tag/v0.1.0}
}
```

## License and acknowledgments

No project license has been assigned. See [third-party notices](docs/THIRD_PARTY.md) for upstream terms. The study uses [RoboGauge](https://github.com/wty-yy/RoboGauge), the [Go2 controller project](https://robogauge.github.io/complete/), [Unitree Go2 geometry](docs/GO2_LICENSE.txt) and [MuJoCo](https://github.com/google-deepmind/mujoco). The base actors and meshes are downloaded from upstream.
