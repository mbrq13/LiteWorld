# Reproducing the counterfactual reset pilot

Run from the repository root. Use the [pinned historical environment and
RoboGauge actor assets](../cc/REPRODUCE.md). The counterfactual process uses
MuJoCo 3.3.7 as its physical reference and reuses the shared CUDA fit lock.
Public pretrained weights stay in the existing ignored cache.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c results/cf/gauge_assets.sha256
.venv/bin/python -m pytest -q tests/test_reset_learning.py
.venv/bin/python -m liteworld.reset_learning.collect calibration runs/crs/calibration-copy --workers 3
.venv/bin/python -m liteworld.reset_learning.collect calibration runs/crs/stress-copy --config configs/crs_stress.json --workers 3
.venv/bin/python -m liteworld.reset_learning.collect calibration runs/crs/switch-copy --config configs/crs_switch.json --workers 3
.venv/bin/python -m liteworld.campaign.watchdog configs/crs_queue.json runs/crs/queue
.venv/bin/python -m liteworld.reset_learning.diagnostic runs/crs/diagnostic
.venv/bin/python -m liteworld.reset_learning.live_audit runs/crs/diagnostic/train runs/crs/diagnostic/live_audit.json
flock .cache/cc/gpu.lock .venv/bin/python -m liteworld.reset_learning.neural runs/crs/diagnostic --device cuda
```

Each shard has a JSON outcome table and pickle-free NPZ snapshots. The
integration state, gain, friction and mass arrays, actor memories, last
action, goal-conditioned history and finite restoration schedule suffice
to replay the selected continuations. Contact tuples are saved for auditing
and reconstructed by MuJoCo upon restoration. Reuse the same manifest for
an interrupted run. The scene starts with MuJoCo home pose and rolls the
real actor forward to each reached state before saving any snapshot.

The watchdog reuses the verified project queue implementation. A Luna Low
unattended probe returned a Codex usage limit. This run uses the deterministic
90-second telemetry path and Orca phase completion wakeups. The parent file
retains a hard 24-hour deadline. Start the queue in a persistent Orca terminal
and provide its coordinator destination if wakeups are needed.

Run `MUJOCO_GL=egl .venv/bin/python scripts/crs_demo.py media/crs_replay.mp4`
for synchronized simulation of one calibration key. Capped torque and drive
gain schedules match the reference collector. The clip was selected for a
different 15- versus 45-tick outcome to illustrate the control mechanism.

```bash
sha256sum -c results/crs/archives.sha256 results/crs/report.sha256
.venv/bin/python scripts/crs_verify.py results/crs
.venv/bin/python -m liteworld.reset_learning.replay_policy runs/crs/diagnostic results/crs/policy_replay.json
MPLBACKEND=Agg .venv/bin/python scripts/crs_evidence.py
cd paper
latexmk -pdf -halt-on-error -interaction=nonstopmode -jobname=crs_report_v0 crs_v0.tex
```

The release verifier covers 472 independent scenario keys and 944 actor rows.
The bundles contain no upstream actor weights, credentials or final-reserve
trials. The filenames in `archives.sha256` resolve from the repository root.
Use the original pinned revisions in the shard manifests to reproduce the
raw data. The current outcome writer corrects the fault-onset metadata.

The original split-201 acquisition predates the first source commit. Its
raw shard bytes and simulator source digest are available, and its key
schedule and physics are reproduced by the broad-distribution path. A
byte-for-byte regeneration from an independently tagged source revision
was not established for split 201. The analytical, risk and topology
changes are tracked in the decision log.
