# LiteWorld

**Context-Adaptive World Models for Data-Efficient Quadruped Locomotion under Dynamics Shifts**

LiteWorld tests whether one second of recent interaction helps a predictive controller track velocity commands on a simulated Unitree Go2. A frozen gait policy handles the joints. Small PyTorch models predict the response of the whole closed loop to a proposed velocity command. Every 100 ms, a sampling-based planner chooses a correction using only the observed past.

[Technical report](docs/REPORT.md) · [Methods and references](docs/RESEARCH.md) · [Protocol](docs/PROTOCOL.md) · [Experiment log](docs/STATUS.md) · [Paired rollout video](results/liteworld.mp4)

## Findings

**History improved tracking under in-range shifts. Evidence for generalization to larger shifts was inconclusive.** In 30 paired ID trials the tracking score fell from 0.1666 to 0.1568 (5.9%) with B3. The paired 95% bootstrap interval for B3 minus B2 was [−0.0160, −0.0038]. Both completed every ID trial and covered similar distances.

On nominal terrain, B3 tracked slightly worse than B2. All three OOD score intervals crossed zero. On the slippery slope B3 fell in 11 of 30 attempts, versus six for the uncorrected policy. At 0.6 s, the ensemble made the most accurate velocity forecasts of the full models, with no consistent tracking advantage over B3.

![Paired effects of adding interaction history](results/paired.png)

| Tracking score ↓ | Nominal | ID | OOD slope | OOD slip | OOD load |
|---|---:|---:|---:|---:|---:|
| B0 | 0.141 | 0.190 | 0.347 | 0.562 | 0.402 |
| B1 | 0.125 | 0.174 | 0.310 | 0.539 | 0.397 |
| B2 | 0.122 | 0.167 | 0.309 | 0.542 | 0.400 |
| B3 | 0.124 | 0.157 | 0.278 | 0.527 | 0.368 |
| B4 | 0.123 | 0.154 | 0.283 | 0.496 | 0.371 |
| Single | 0.124 | 0.155 | 0.282 | 0.524 | 0.376 |

The primary comparison is B3 against B2. Each condition uses the same 30 seeds for all six methods. Lower tracking score is better. The score combines forward, lateral and yaw MSE with weights 1, 1 and 0.4 before taking the square root. Failed episodes receive zero velocity after termination against the original target. Forward travel and fall rates are reported alongside tracking. See [per-episode measurements](results/final_episodes.csv), [summary statistics](results/final_summary.csv) and [paired intervals](results/final_paired.csv).

## System

| Component | Contract |
|---|---|
| Physics | Standard CPU MuJoCo, 500 Hz. Torque saturation, sampled friction, payload, inertia, actuator gain, slope, lateral pushes and within-episode switches. |
| Joint control | Frozen Go2 CTS TorchScript at 50 Hz with a five-frame internal memory. Twelve PD targets. |
| Context | 10 × 48 causal features at 10 Hz, including joint encoders, recent policy outputs and commands. MLP output is a 16-dimensional latent. |
| Predictor | Nine observable channels, train-only scaling, residual MLP and six free transitions per rollout. Context stays constant during imagination. |
| Planner | Two CEM iterations, 32 candidates, four elites, 0.6 s horizon. Only the first command executes. The external goal is fixed for all methods. |
| Uncertainty | B4 propagates three independently initialized models and penalizes disagreement in predicted velocity. |

B0 passes through the velocity reference. B1 uses filtered tracking and tilt feedback. B2 uses no history in its world model. B3 uses history. B4 uses the ensemble. Single trains B3 on one-step error only. CTS is identical in every condition.

The sensor interface includes ideal body velocity and clearance estimates. The simulator's physical parameters never enter the encoder. These are simulation results. They do not establish hardware transfer or the total sample efficiency of learning locomotion from scratch.

## Local setup

Run from the project root on Linux. In the completed local workspace, activate the existing environment with `source .venv/bin/activate` and skip installation. For a fresh checkout, follow the setup below. The recorded run used Python 3.10, the system FFmpeg with libx264, EGL and DejaVu Sans. The following commands use an isolated environment and a project-local package cache. The CUDA 12.1 wheel worked on driver 535.309.01. CUDA is optional for inference.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python /usr/bin/python3 .venv
source .venv/bin/activate
uv pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python scripts/fetch.py
liteworld benchmark
```

The downloader obtains only the model, its referenced meshes, the deployment weights and license from the [pinned Go2 distribution](https://github.com/yryr101/wty_go2_rl_gym/tree/004304b8b77bf31461bc4910dc77e0432b492362). It checks Git blob IDs before writing. The original notices are [preserved here](docs/UPSTREAM_LICENSE.txt). No upstream training framework is needed. After installation and asset retrieval, experiments run offline.

## Reproduce

The repository includes the selected LiteWorld weights under `runs/{pilot,full}/`. To check the supplied results and replay the comparison with the existing models, run the following.

```bash
python scripts/verify.py
liteworld visualize --video
liteworld evaluate --study final
```

For an end-to-end run in a fresh checkout, use `liteworld all --hours 8`. The cap is configurable. Stages run in separate processes so GPU initialization is isolated from CPU simulation workers. The equivalent individual steps are listed below.

```bash
liteworld benchmark
liteworld generate --stage pilot
pytest -q
liteworld train --stage pilot
liteworld evaluate --study difficulty
liteworld evaluate --study calibration
liteworld generate --stage full
liteworld train --stage full --device auto
liteworld evaluate --study validation
liteworld evaluate --study fast
liteworld evaluate --study final
liteworld predict
liteworld visualize --video
python scripts/verify.py
python scripts/summarize.py
```

Generation requires the base validation benchmark. The tests use real assets and pilot episodes. The default full fit trains plain, ctx0, single, ctx1 and ctx2. To train just one predictor, pass e.g. `--models ctx0`. Use `--device cpu` for CPU fitting. The [base config](configs/experiment.json) contains the original 64-candidate planner. The fast and final studies use the validated 32-candidate setting recorded in the [final protocol](results/final_protocol.json).

Generation reuses completed episode files. Fitting resumes at epoch boundaries from local `*.last.pt` optimizer snapshots. Evaluation atomically saves one JSON file per episode under `runs/<study>/episodes` and skips those completed under the same protocol and model hashes. Re-run the interrupted command. Use a fresh checkout or archive local outputs before changing physics, architecture or study settings. Regeneration writes to the same results paths. Wall times and GPU floating-point results can vary across machines.

## Evidence

- [Hardware](results/hardware.txt), [dependency lock](requirements.lock), [asset hashes](results/assets.sha256.txt), [base-controller validation](results/benchmark.json) and [compute log](results/compute.csv).
- [Dataset audit](results/full_audit.json), [episode assignments](results/full_manifest.json), [selected B3 training curve](results/full_ctx0.json) and [forecast RMSE](results/prediction.csv).
- [Prediction latency](results/inference.csv), [planning latency](results/planning.csv), [pilot difficulty](results/difficulty_summary.csv) and [recalibrated pilot](results/calibration_summary.csv).
- The two 8 s clips use the first held-out seed on ID and OOD slope. Poses come from MuJoCo integration at 50 Hz, rendered at 25 fps. The video shows measured and commanded velocities under the same event schedule.
