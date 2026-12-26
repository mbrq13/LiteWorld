# LiteWorld | Learning When and How to Recover

**Can a Go2 learn to intervene while recovery is still physically possible?** We study short feedback maneuvers over a frozen gait in MuJoCo. The experiment separates availability of a rescue action, selection of that action and activation during locomotion.

[Working paper](docs/skills/PAPER.md) · [Research review](docs/skills/RESEARCH.md) · [Primary protocol](docs/skills/PROTOCOL.md) · [Physical audit](docs/skills/PHYSICS.md) · [Reproduction guide](docs/skills/REPRODUCE.md) · [Study log](docs/skills/STATUS.md)

## What happened

**The predictive intervention did not beat Guard or V2-R.** On 80 new paired courses, the recoverability curriculum selected five times as many usable rescues as uniform sampling at equal simulation cost. It also triggered on every unperturbed course. Against V2-R, the difference in success was −5.42 percentage points (paired 95% interval −12.50 to +0.42). The intervention retained 83.1% of V2-R's effective progress, below the required 95%.

| Controller | Goals | Success | Falls | Effective progress |
|---|---:|---:|---:|---:|
| Frozen gait | 22/80 | 27.5% | 57.5% | 1.448 m |
| Guard | 26/80 | 32.5% | 66.3% | 1.333 m |
| V2-R | 30/80 | 37.5% | 60.0% | 1.640 m |
| Fixed feedback | 30/80 | 37.5% | 62.5% | 1.538 m |
| Uniform initialization | 74/240 | 30.8% | 67.5% | 1.328 m |
| Failure-focused | 77/240 | 32.1% | 65.8% | 1.348 m |
| Recoverability curriculum | 77/240 | 32.1% | 65.8% | 1.362 m |

Each learned curriculum repeats the same courses with three independently trained models. [All systems and terrain families](results/skills/summary.csv) · [Paired comparisons](results/skills/paired.csv) · [Timing of failures](results/skills/timing.csv) · [Crossed push test](results/skills/impulse_summary.csv) · [CTS100 transfer](results/skills/transfer_summary.csv) · [RoboGauge subset](docs/skills/EXTERNAL.md)

![Effects relative to other controllers](results/skills/effects.png)

## Why it matters

- Of 123 historical windows, 67 had already hit a barrier. Only 5 of 33 first clearance failures showed sustained, supported progress within the next 1.5 seconds. [Inspect the replays](results/skills/history.mp4).
- A first diagnostic search found no unique saves from joint corrections. A second library of command maneuvers found 5/24 sustained saves with one second of lead and none at 100 ms. The subset retained for learning covered four of the five. [Feasibility study](results/skills/feasibility.png).
- The [student](src/liteworld/skills/learn.py) learns which feedback option and duration to choose and estimates its advantage over continuing. The [supervisor](src/liteworld/skills/run.py) uses sensor history, estimated obstacle geometry and current commands at 10 Hz. The motor controller stays frozen at 50 Hz. Only diagnostic search uses future simulation.
- An [independent replay](results/skills/shift.csv) replaced the training guide with Guard throughout 2,304 held-out branches. The best action agreed only 29.5% of the time. A successful recovery label depends on what the controller will do next.

[Watch Guard and the predictive policy side by side](results/skills/comparison.mp4). Both scenes were selected before scoring. Telemetry continues after historical termination to show whether the robot regains its footing. All results are simulated.

## Reproduce locally

Use Linux, Python 3.10 and uv. Verify the released evidence on CPU with the locked environment.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python /usr/bin/python3 .venv
source .venv/bin/activate
uv pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
uv pip install --no-deps -e .
python -m liteworld.skills verify
```

Fetch [pinned Go2 assets](docs/UPSTREAM_LICENSE.txt) and the separate benchmark checkout for simulation. The [data archive](results/skills/data_archive.sha256) can be extracted at the repository root. Skip V3 generation when the archive is present. A fresh fit requires CUDA. The last command runs all study stages in an isolated directory with a 24-hour limit, resuming completed work on subsequent invocations.

```bash
python scripts/fetch.py
bash scripts/fetch_gauge.sh
python -m liteworld.cf generate
bash scripts/refit_skills.sh 24
```

[Selected models](runs/skills/) · [Matched acquisition costs](results/skills/curricula.csv) · [Independent refits](results/skills/repeat.csv) · [Tests](tests/test_skills.py) · [Resource measurements](results/skills/profile.json)

## Earlier studies

[V4 recoverability and acquisition](README_V4.md) · [V3 counterfactual risk](README_V3.md) · [V2 visual prediction](README_V2.md) · [V1 adaptive dynamics](README_V1.md). Each retains its own evaluation contract and evidence.
