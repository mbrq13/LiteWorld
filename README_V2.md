# LiteWorld V2

**Perceptive and Risk-Aware World Models for Quadruped Locomotion**

Can a robot anticipate an obstacle before contact and distinguish it from an invisible loss of traction? LiteWorld studies those questions on a simulated Unitree Go2. The gait policy stays frozen. A recurrent world model forecasts how the body and local depth view will change under candidate velocity commands. A sampling-based controller replans every 100 ms.

[Technical report](docs/v2/REPORT.md) · [Experimental protocol](docs/v2/PROTOCOL.md) · [Research notes](docs/v2/RESEARCH.md) · [Video comparison](results/v2/comparison.mp4) · [Original V1 results](README_V1.md)

## Results

**Vision helped anticipate collisions. The learned risk penalty did not reduce falls.** At 0.8 s, the visual model reduced forward-speed RMSE by 28% and raised average precision for first barrier contact from 0.143 to 0.781 relative to the proprioceptive model. Fall average precision fell from 0.566 to 0.455.

V2-R completed 101 of 120 courses versus 78 for the historical B3 controller. The paired gain was 19.2 percentage points (95% bootstrap interval 15.0 to 23.3). Isolated obstacles account for 20 of the 23 additional successes. Guard, which combines a proprioceptive model with a geometric check on depth, completed the most courses. V2-V and V2-R recorded equal numbers of successes and falls.

![Success, falls and contacts for six course families](results/v2/courses.png)

| Controller | Success / 120 | Falls | Contacts | Effective m ↑ | Capped s ↓ | Tracking ↓ | Decision p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 65 | 11 | 34 | 2.69 | 5.50 | 0.377 | 0.06 |
| B3 | 78 | 14 | 35 | 2.67 | 5.25 | 0.368 | 10.17 |
| B4 | 76 | 10 | 34 | 2.80 | 5.27 | 0.363 | 25.52 |
| Depth | 96 | 18 | 3 | 3.44 | 5.30 | 0.304 | 0.77 |
| V2-P | 79 | 13 | 36 | 2.70 | 4.72 | 0.401 | 16.86 |
| V2-V | 101 | 17 | 2 | 3.45 | 4.52 | 0.265 | 19.46 |
| V2-R | 101 | 17 | 6 | 3.49 | 4.59 | 0.265 | 20.49 |
| RiskOnly | 80 | 11 | 31 | 2.77 | 4.88 | 0.317 | 19.82 |
| Guard | 103 | 15 | 1 | 3.55 | 4.35 | 0.279 | 17.68 |

[All pooled metrics](results/v2/final_pooled.csv) include per-axis errors and dispersion. Tracking is the weighted velocity error defined in the protocol. A failed attempt costs six seconds. A fall or barrier contact zeroes effective progress. A single attempt can count in both failure columns. Decision times exclude image acquisition.

The task is to cross a gate at 4.1 m within six seconds and finish the attempt without falling or touching a barrier. All nine controllers see matched scenarios. The table averages six courses and 20 seeds per course. The [episode records](results/v2/final_episodes.csv), [per-course summary](results/v2/final_summary.csv) and [paired comparisons](results/v2/final_paired.csv) expose both successful and failed attempts. The [18-second video](results/v2/comparison.mp4) uses the first test seed on three courses, selected before evaluation.

## Architecture

| Stage | Implementation |
|---|---|
| Contact dynamics | CPU MuJoCo at 500 Hz, 12 saturated PD actuators, randomized friction, trunk mass and inertia, motor gain, ramps, blocks and pushes |
| Locomotion | Public Go2 CTS TorchScript at 50 Hz, unchanged from V1 |
| Sensing | Trunk-mounted 80 × 80 pinhole depth camera at 10 Hz, joint and inertial signals, action history, ideal odometry and downward range |
| Belief | Three spatial CNN observations and ten proprioceptive/action samples through a 96-unit GRU |
| Imagination | 128-unit command-conditioned recurrence, eight future physical states, 35 spatial depth features per step and first-event hazards |
| Planning | Two CEM iterations over 48 command sequences, soft footprint constraint from local depth, calibrated event cost and marginal CVaR |

B0, B3 and B4 rerun the original frozen controller, adaptive MPC and ensemble. Depth uses a geometric rule. V2-P plans from proprioception. Guard adds depth-based obstacle handling to V2-P. V2-V adds the visual model with the same guard. V2-R also uses learned event risk. RiskOnly removes the guard from V2-R. These comparisons separate the benefits of measured geometry from those of learned perception and risk.

## Run locally

In the completed workspace, activate the existing environment with `source .venv/bin/activate`. For a fresh Linux checkout use Python 3.10, FFmpeg with libx264, EGL and DejaVu Sans. Run from the repository root.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python /usr/bin/python3 .venv
source .venv/bin/activate
uv pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python scripts/fetch.py
```

The [Go2 assets](https://github.com/yryr101/wty_go2_rl_gym/tree/004304b8b77bf31461bc4910dc77e0432b492362) are fetched separately, checked against pinned identifiers and excluded from Git. See [license notices](docs/UPSTREAM_LICENSE.txt). The repository includes LiteWorld's own selected [V2 weights](runs/v2/) and the original V1 models. After setup all computation is local. Training uses CUDA. Replay and control use CPU PyTorch.

```bash
python -m liteworld.v2 verify      # stored tables, pairing, confidence intervals and weights
python -m liteworld.v2 evaluate    # execute or resume the full closed-loop suite
python -m liteworld.v2 plots
python -m liteworld.v2 video       # checks trajectories against local raw episode records
```

For a complete rebuild, use `python -m liteworld.v2 all --hours 12` in a fresh checkout. Add `--reselect` before collection to repeat hardware-dependent resolution and batch selection. By default the saved profiles preserve the recorded settings. The pilot chooses history length and encoder using validation loss and measured cost. Timing variation can change that decision on a new machine.

The individual commands in execution order are listed below. Each name follows `python -m liteworld.v2`.

```text
sensor → pilot-data → profile → pilot-fit → full-data → subset → fit
validate → calibrate → branches → evaluate → diagnose → plots → video → verify
```

The test suite uses real simulator assets and pilot data. Run `liteworld generate --stage pilot` for the V1 integration tests if its data are absent, then `python -m liteworld.v2 pilot-data` and `pytest -q`. The V1 benchmark record is included. Use [V1 instructions](README_V1.md) to reproduce that historical study separately.

Compressed datasets, raw rollouts, downloaded assets, local caches and optimizer snapshots are ignored. Generation resumes by episode, training by epoch and evaluation by matched scenario. Commands write to the same version-specific output directory. Use a fresh checkout before changing architecture, data semantics or protocols. The V2 workflow never retrains V1 weights.

## Evidence and limits

The [closed-loop warning analysis](results/v2/final_policy_risk.csv) measures how much notice the model provided before actual incidents. The [experiment log](docs/v2/STATUS.md) covers failed pilots, resource use and changes before test. [Forecast errors](results/v2/test_forecast.csv), [first-event calibration](results/v2/test_first_event.csv), [same-start action interventions](results/v2/branches.csv) and [physical probes](results/v2/probes.csv) address different parts of the research question. Model files and metrics are small enough to inspect locally.

These experiments assume clean simulated depth and ideal state estimates. The route is a short straight corridor with local detours. No hardware transfer was evaluated. V1 and V2 have different command envelopes and planning horizons. Use the within-V2 controls to attribute individual effects.
