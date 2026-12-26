# Reproduction and data dictionary

Use the [root instructions](../../README.md) from a new copy. Numeric verification reads the committed tables, official outputs and weights without a GPU or network. Simulation requires pinned simulator assets. Training requires the CUDA environment, and video requires EGL, DejaVu Sans and FFmpeg with libx264. RoboGauge uses a separate MuJoCo version under `.cache/cf/deps`. The dependency launcher imports the upstream registry before forking. Run from the repository root.

```bash
source .venv/bin/activate
python -m liteworld.skills verify
python scripts/fetch.py
bash scripts/fetch_gauge.sh
python -m liteworld.cf generate
bash scripts/refit_skills.sh 24
pytest -q tests/test_skills.py
```

The V3 generator is needed only for original test archives absent from the local data package. It reuses existing sources. The isolated runner links data and older study files, then retrains and reruns the skills study under `.cache/skills/refit`. Rerun to resume. The first invocation shares saved data if present. Use a fresh extraction without new data to repeat generation. The time limit applies to the invoked runner, including all child stages. Historical tests have separate data requirements described in the archived READMEs.

For a cached run use `python -m liteworld.skills all --hours 24`. Individual names below replace `all`. The cached path reuses completed reports and matching checkpoint filenames and reconstructs missing episode logs and tables. Use the isolated command when comparing different code or data. Direct runs regenerate derived files in place.

| Stages | Purpose |
|---|---|
| audit, history | Replay V3 nominal incidents through the deadline, produce the retrospective video |
| gate, pulse | Restore incident prefixes, evaluate command and joint authority and released maneuvers |
| pilot, pilot-fit | Collect 32 training and 32 validation sources and compare selection objectives |
| full, train, test | Complete acquisition, fit selected objectives and audit held-out option choices |
| baseline, skills, transfer | Run frozen, analytical and learned controllers including the independent CTS100 transfer |
| gauge | Evaluate level 5 through the pinned Single pipeline |
| alignment | Check the held-out states again with the deployment planner throughout each branch |
| impulse, profile | Run the independent crossed impulse diagnostic and local microbenchmarks |
| report, video, verify | Cluster estimates, figures, checked rollouts and numerical reconstruction |

## Episode records

All archives use NumPy with `allow_pickle=False`. Each `datasets/skills/<seed>.npz` contains one Guard trajectory's queries. [Manifest](../../results/skills/full.csv) lists hashes and charged ticks. The 10 Hz controller observes idealized body velocities and downward range, an IMU-like projected gravity and angular rates, joint state, previous CTS outputs and previous commands. These estimates are ideal simulator measurements. Geometry is a local obstacle segment from depth and odometry. No global terrain or dynamics parameters enter the policy.

| Field | Interpretation |
|---|---|
| task | JSON scene, physical parameters and scheduled exogenous events for replay only |
| events, t | Prefix instability, fall and barrier flags, and six pre-action decision indices |
| integration, memory, last | MuJoCo integration state, recurrent TorchScript buffer and last actuator policy output at each anchor |
| meta | State, obstacle estimate and age, current base command for reconstructing branch continuation |
| x | Six 153-channel input vectors. Three 48-channel history rows (−9, −4 and 0 ticks), reference, current Guard command and tracked segment. No detection is encoded as (4,0,0). |
| y | Six states × eight options × seven fields. Utility, violation, sustained save, advance, stable finish, posture/contact penalty and torque-displacement proxy |

Snapshots are taken after current Guard inference. The rest of the teacher trajectory uses a feedback depth rule, so no future Guard optimizer state is required. The initial observation and action use Guard's 80-pixel depth. Subsequent simulated teacher frames use 32-pixel ray casting. Recompute the candidate from the saved state and option index in [the replay test](../../tests/test_skills.py). Branch physics always executes 16 ticks regardless of events. Scheduling, contact geometry and actuator parameters come from the saved course. Curricula use the same bank charge. Optimization has deterministic per-epoch permutations and local optimizer checkpoints.

Each `datasets/skills/audit/<seed>_<tick>.npz` stores the historical generalized coordinates and a JSON array of telemetry. Full benchmark trial records are stored as CSV. Strict scores truncate at the first legacy fall. Post-terminal observations stay separate. Invalid actuator output ends complementary telemetry immediately. Sensitivity counts and resource traces accompany the paper.

## Additional diagnostics

The post-selection `alignment` stage replays Guard prefixes from seeds 1040000–1040047 and checks the state, recurrent buffers, last actuator action and 153 policy inputs against the saved snapshots. Guard's subsequent controller state includes the optimizer mean, prior command and PyTorch generator state. The obstacle tracker and command history are branched independently. The 16-tick comparison executes one selected skill, with no second intervention. `decisions.csv` indexes the ordered BANK array. `alignment.csv` uses the primitive identifier at that index. `option_effects.csv` reports differences from hold and an interval resampling the 48 sources after averaging their six starts. No outcomes are used in training.

For an optimization-only repeat run `bash scripts/repeat_skills.sh` with the data available. This writes fits to `.cache/skills/repeat` and compares the states to the selected archive. An interrupted fit resumes at the last completed epoch. To start from scratch use a fresh directory. When using pre-existing cached outputs, changing a model or data file does not automatically invalidate dependent results.
