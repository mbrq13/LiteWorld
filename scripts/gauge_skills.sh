#!/usr/bin/env bash
set -eu
export PYTHONPATH="$PWD/.cache/cf/deps:$PWD/.cache/cf/RoboGauge:$PWD/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c results/cf/gauge_assets.sha256
python -m liteworld.skills.external base
python -m liteworld.skills.external skill
