# Reproduce the adaptive locomotion campaign

The historical release and its artifacts remain under [CC reproduction](../cc/REPRODUCE.md).
Use its pinned CPU environment and upstream asset fetch. The campaign uses
MuJoCo 3.3.7 and the two checked RoboGauge actor exports. The upstream
artifacts remain in the local cache with their notices. The new results
contain generated observations and scores without upstream weights or meshes.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
sha256sum -c results/cf/gauge_assets.sha256
.venv/bin/python scripts/cc_release_audit.py
.venv/bin/python -m liteworld.campaign.demo
```

Use `--viewer` to inspect the corrected actor with MuJoCo's interactive viewer.
Use `--video` for a synchronized reference and fixed-correction recording.
The packaged demonstration illustrates one development case selected to show
the simulated response. Its outcomes do not estimate a recovery rate.

```bash
.venv/bin/python -m liteworld.campaign.demo --video runs/cda/replay.mp4
MPLBACKEND=Agg .venv/bin/python scripts/cda_figures.py results/cda paper/figures
.venv/bin/python scripts/cda_report.py results/cda paper
cd paper
latexmk -pdf -halt-on-error -interaction=nonstopmode -jobname=cda_report_v0 cda_v0.tex
```

## Independent simulations

Use fresh directory names for independent reruns. Existing shards carry
their own locked design. The coordinator ran the [watchdog](watchdog.md)
with local process monitoring. Use two worker processes if your host is
shared or memory-constrained. Concurrent phase monitors share an exclusive
GPU lock and a global model-invocation lock. The original authority phase
and subsequent phases used CPU simulation.

```bash
.venv/bin/python -m liteworld.campaign.screen runs/cda/calibration-repro --workers 2
.venv/bin/python -m liteworld.campaign.authority configs/cda_authority.json runs/cda/authority-repro --workers 2
.venv/bin/python -m liteworld.campaign.timing runs/cda/timing-repro --workers 2
```

The authority evaluator checks all per-controller keys, family levels,
early failure masks, ordered action branches, finite results and horizons.
The archive binds the validated shards by SHA-256. The timing test has
independent scenario keys and keeps the intervention family and outcome
clock matched. The pilot queue is conditional on the verified authority
gate. The historical first-probe development ablation is reproducible
from the archived training and validation data.

## Replay bundles and campaign checkpoints

The [release tables](../../results/cda) distinguish authority, validation,
early-force and residual-RL results. The bundles include scenario shards,
seed outcomes, and only the correction models fit in this campaign.
The checkpoints include a scoped [MIT notice](../../results/cda/CHECKPOINT_LICENSE.txt)
and per-file hashes. Unpack into a fresh ignored path before reproducing
the independent comparisons.

```bash
sha256sum -c results/cda/authority_replay.sha256 results/cda/development.sha256 results/cda/report.sha256
unzip -n results/cda/development_replay.zip -d .cache/cda/replay
python scripts/cda_residual_compare.py .cache/cda/replay
python scripts/cda_error_audit.py .cache/cda/replay/early-force
python scripts/cda_force_information.py .cache/cda/replay/early-force .cache/cda/force-information.json
```

The [continuous residual specification](residual_rl.md) gives the
on-policy collection budget. The final evaluator requires a successful
independent pilot and a frozen evaluation manifest. This release preserves
the reserved split descriptors and reports no final test results.

The 21 four-family fits retain per-fit training, learner and weight digests.
The earlier nine early-force weights predate those manifests. The checkpoint
archive records their file digests, and the [independent replay](timing_review.md)
reproduced their released validation choices from the recorded evidence.

The independent scientific review reconstructed the [failed learning gate](pilot_outcomes_review.md).
The final independent engineering check at `4197980` verified both historical
ancestors, all three archive checksums and 363 allowed ZIP entries. It rebuilt
the report with identical extracted text and rendered pages, replayed 60,384
discrete decisions and 480 residual actions, and independently confirmed the
final lock was refused. The [earlier engineering review](engineering_review.md)
records gaps found at `002b097` before the acquisition and retry fixes.

```bash
.venv/bin/python scripts/cda_learning.py > runs/cda/historical-development-ablation.json
.venv/bin/python scripts/cda_registry.py runs/cda
```

The research decision log describes split boundaries, candidate controls
and evidence thresholds. The independent [scientific audit](initial_review.md)
and [authority review](authority_review.md) document the physical and
statistical checks. Neither the scheduled capped trials nor their recovery
endpoint are native RoboGauge Stress scores. The published [native
benchmark archive](../cc/STRESS.md) covers the frozen exports separately.
