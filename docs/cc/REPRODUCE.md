# Reproducing the Go2 study

Use Linux x86-64, Python 3.10, uv, FFmpeg and GNU coreutils. Work at the
repository root. The [study log](../../results/cc/registry.jsonl) records
the original host and phase timings. The ordinary replay path uses CPU
only. Training requires a CUDA-compatible GPU. The reference computer used
an i5-10300H and GTX 1650. No cloud, Isaac Sim or driver installation
is required. Keep existing environments and historical versions intact.

## Environment

For the CPU demo, replay and tests, start with [installation](INSTALL.md).
For a fresh CUDA training checkout, use the original study lock below.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
uv pip install --no-deps -e .
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

For the full Go2 study tests and official evaluation, install a separate
dependency tree. It contains MuJoCo 3.2.3 for RoboGauge. The local study
uses 3.3.7. Only the official launcher inserts the secondary import paths.

```bash
bash scripts/fetch_gauge.sh
python scripts/cc_gauge.py verify
python -m pytest -q tests/test_cc*.py
```

[Control audit](CONTROLLERS.md) documents asset hashes, optional export
downloads and why model names alone cannot identify official scores.
The two primary controllers remain upstream assets.

## Inspect the release without simulating

```bash
export LW_CC_ROOT="$PWD"
sha256sum -c results/cc/replay.sha256
python scripts/cc_replay.py unpack
python scripts/cc_verify_fit.py
python scripts/cc_replay.py verify
```

To regenerate the tables and the paired figure without simulation, run
the following in a separate checkout after unpacking. Keep the original
results as a reference for comparison.

```bash
python -m liteworld.cc.report
python -m liteworld.cc.diagnose
python -m liteworld.cc.opportunity
python -m liteworld.cc.attrition
MPLCONFIGDIR="$PWD/.cache/mpl" python -m liteworld.cc.effects
```

The unpacker accepts identical existing files and refuses to overwrite
different ones. The verifier recomputes the gate, loads frozen weights and
replays selections against every reached branch. The fit verifier binds
the original artifact hashes, so use it on the release. An independent
CUDA fit can have different bytes. The manuscript uses aggregate estimates,
not checkpoint bit identity, for scientific comparisons.

Each `datasets/cc/<stage>/` directory contains an ordered manifest and
NumPy blocks indexed by starting row. No pickle is needed. Array order is
specified in [the simulator contract](PHYSICS.md) and [fit plan](FITS.md).
`full[row, column, :]` contains success, survival, raw tracking error, work,
return, fall tick, onset and tilt. `short` supplies the alternative endpoint
for screening. Do not combine `validation_original` with `validation`.
The former contains interrupted pre-amendment blocks included for audit.
The original files remain in place. Stable IDs encode split, family and
replicate. Controllers sharing a key share physical draws. The prefix-only
`rollin` table stores controller, history, early flag and step count. It
has no key or outcome column. Its order follows training replicates 80–159
within each scheduled family, each replicate in CTS then MoE order. The fit
verifier reconstructs and checks that order. A `roll` of −1
is a first probe, and a nonnegative value identifies the local first action
that produced this second state. Each test choices file gives, for each
method and seed, the first and second local columns and the row index into
the shared second table. Map columns via the manifest's bank before calling
the simulator. Keep the roll-in, split, ordered action names and checkpoint
together.

## Independent refit

Choose a fresh output directory on the same filesystem. The scripts can
resume atomic shards. Preserve the same absolute deadline on resume.
Resetting the deadline is a new budget. A full independent reproduction
begins with the frozen baseline screen. The archived incident is not
regenerated. Fitting is conditional on the gate. The GPU lock is shared
by local fits from this checkout. The official command uses CPUs 6 and 7
by default. Set `LW_CTS_CPU` and `LW_MOE_CPU` to available logical CPUs on
another host.

```bash
export LW_CC_ROOT="$PWD/.cache/cc/reproduction"
export LW_WORKERS=2
start=$(date +%s)
export LW_DEADLINE=$((start+86400)) LW_SCREEN_DEADLINE=$((start+14400))
LW_STRESS_NAME=reproduction bash scripts/cc_stress.sh &
stress=$!
bash scripts/cc_screen.sh
bash scripts/cc_study.sh gate
python -c 'import os,json,pathlib; p=pathlib.Path(os.environ["LW_CC_ROOT"])/"results/cc/authority.json"; assert json.loads(p.read_text())["passed"]'
bash scripts/cc_study.sh fit
bash scripts/cc_study.sh
python -m liteworld.cc.report
python -m liteworld.cc.diagnose latency
python -m liteworld.cc.diagnose memory
python -m liteworld.cc.diagnose
python -m liteworld.cc.opportunity
python -m liteworld.cc.attrition
python -m liteworld.cc.audit
python -m liteworld.cc.deploy
MPLCONFIGDIR="$PWD/.cache/mpl" python -m liteworld.cc.figures
MPLCONFIGDIR="$PWD/.cache/mpl" python -m liteworld.cc.effects
MUJOCO_GL=egl python -m liteworld.cc.film
MUJOCO_GL=egl python -m liteworld.cc.film learned
wait "$stress"
```

The Stress launcher writes separately under
`results/cc/gauge/experiments/$LW_STRESS_NAME` and reuses two hashed native
profiles. See [the benchmark instructions](CONTROLLERS.md) for fresh
63-cell commands. Only the top-level validated YAML per policy is a full
score. Local perturbation results, upstream Single, and Stress have
different denominators.
See [Stress verification](STRESS.md) to reaggregate the archived native logs.
Check both full-run archives with
`(cd results/cc/gauge/experiments/stress01 && sha256sum -c logs.sha256)`.

## Inference and scope

`liteworld.cc.deploy.Selector(11, "static")` loads one frozen utility model
and one risk model. Call it on a live simulator's `history()` and `"cts"`
or `"moe"` at ticks 85 and 105. The return value is the **global** simulator
action. Zero means abstention. Pass the selected action once to `run` and
advance at least 15 ticks before another intervention. See
[direct replay](../../src/liteworld/cc/deploy.py) for executable usage.
The environment supplies timing and failure termination. This interface is
for the scheduled simulation experiment and has no hardware safety claim.
