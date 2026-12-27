# Installing and verifying LiteWorld v0

The tested CPU configuration uses Linux x86-64, CPython 3.10, PyTorch
2.5.1+cpu, NumPy 1.26.4 and MuJoCo 3.3.7. Use Bash, Git, curl, tar, GNU
coreutils and [uv](https://docs.astral.sh/uv/). On Linux the MuJoCo
bindings require OpenGL runtime libraries, even when no window is opened.
Rendering needs an OpenGL context. The [demo guide](DEMO.md) covers EGL,
FFmpeg and interactive playback.

## CPU installation

Start in a new checkout. The [CPU lock](../../requirements-cpu.lock)
pins the Linux CPython 3.10 wheel by SHA-256. The editable install makes
the package importable from the scripts. Run commands at the repository
root so that relative asset paths resolve.

```bash
git clone https://github.com/mbrq13/LiteWorld.git
cd LiteWorld
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements-cpu.lock
uv pip install --no-deps -e .
uv pip check
export LW_CC_ROOT="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

In a new shell, repeat the activation and export lines. For an independent
CUDA refit use the [original training environment](REPRODUCE.md) in a
separate checkout. None of the verification steps below requires training.

## Check the live controllers

```bash
bash scripts/fetch_gauge.sh --assets-only
python -m liteworld.cc.demo --check
```

The fetcher downloads [the pinned RoboGauge release](../../configs/cf.json)
to `.cache/cf/RoboGauge`. It checks the [full resource and source
digest](../../src/liteworld/cc/gauge.py) including the visual meshes,
then checks the [per-file SHA-256 list](../../results/cf/gauge_assets.sha256).
Repeat the command to verify a local copy. If a cache has changed, move it
aside and fetch again. Both TorchScript actors are required because the
simulator supports branching to either controller.

The demo uses the checked-in [utility](../../runs/cc/static_11.pt)
and [risk](../../runs/cc/static_risk_11.pt) predictors. The selector
checks the weight hashes and action order and reads the calibrated
margin from the [deployment manifest](../../results/cc/deployment.json). Only load models
from a trusted checkout. See [third-party notices](../THIRD_PARTY.md)
for redistribution details.

## Verify archived predictions and results

```bash
sha256sum -c results/cc/replay.sha256
python scripts/cc_replay.py unpack
python scripts/cc_verify_fit.py
python scripts/cc_replay.py verify
```

These commands work without upstream downloads. The [archive](../../results/cc/replay.zip)
ships in Git and contains 3,223 NumPy blocks and 16 manifests generated
in simulation. Extraction creates `datasets/cc` and refuses to replace
conflicting files. The fit audit checks 42 fits. The replay checks
selections against recorded branches, including 36 methods and fit
variants per split. A successful check ends with
`Improvement gate passed = False`, the study's joint verdict.

For a second check, [reconstruct the paired rates and intervals](../../scripts/cc_release_audit.py)
directly from the archive. This uses NumPy alone and prints CSV.

```bash
python scripts/cc_release_audit.py
```

After installing the live controllers and unpacking the archive, a longer
check simulates 218 selected episodes from reset. It covers both
controllers and three fit seeds for the static and aggregate models.
A clean diff means that the live replay table matches the archived one.
Use a disposable checkout because this command regenerates the tracked CSV.

```bash
python -m liteworld.cc.deploy
git diff --exit-code -- results/cc/replay_check.csv
```

The [reproduction guide](REPRODUCE.md) explains the data layout, remaining
tables and full refit.

## Verify RoboGauge and run the study tests

```bash
bash scripts/fetch_gauge.sh
python -m pytest -q tests/test_cc*.py
python scripts/cc_gauge.py verify
PYTHONPATH="$PWD/.cache/cf/deps:$PWD/src" python scripts/cc_stress_verify.py > .cache/stress-check.csv
cmp .cache/stress-check.csv results/cc/gauge/stress.csv
```

The full fetch also installs the [local evaluator dependencies](../../configs/gauge.lock)
under `.cache/cf/deps`. Keep this directory out of the regular Python
path because it contains MuJoCo 3.2.3. The profile check tests the
upstream adapter and aggregation on two cells per policy. The Stress
verifier separately reaggregates **all 126 cells** from the native logs.
An empty `cmp` result with exit status zero confirms that the CSV matches.
[Stress verification](STRESS.md) details the exceptions retained in the
upstream results. Neither command measures a LiteWorld Stress score.

## Optional historical integration tests

Use a disposable checkout with the CPU environment and full fetch above.
The V1 and V2 pilot generators refresh timing records. The two historical
archives supply the remaining V3–V5 fixtures. The Recovery archive includes
all 769 V3 source episodes. The Skills archive shares 80 identical episodes,
so extract with `-n` to keep existing files. Install `unzip` for this step.

```bash
(
    set -e
    python scripts/fetch.py
    base=https://github.com/mbrq13/LiteWorld/releases/download/v0.1.0
    for name in Recovery Skills; do
        file="LiteWorld-${name}-Data.zip"
        curl -fL --retry 3 "$base/$file" -o ".cache/$file"
    done
    sha256sum -c results/recovery/data_archive.sha256 results/skills/data_archive.sha256
    unzip -qn .cache/LiteWorld-Recovery-Data.zip
    unzip -qn .cache/LiteWorld-Skills-Data.zip
    liteworld generate --stage pilot
    python -m liteworld.v2 pilot-data
    python -m pytest -q
)
```

For regeneration from the older experiments, see
[V1](../../README_V1.md), [V2](../../README_V2.md),
[V3](../../README_V3.md), [V4](../../README_V4.md)
and [V5](../../README_V5.md). These datasets and the separate CTS150
actor are unnecessary for the Go2 study above.
