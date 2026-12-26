#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
export LW_CC_ROOT="${LW_CC_ROOT:-$PWD/.cache/cc/reproduction}"
mkdir -p "$LW_CC_ROOT/.cache/cc"
budget=$(( ${LW_SCREEN_DEADLINE:-$(($(date +%s)+14400))} - $(date +%s) ))
((budget>0)) || exit 124
flock -n "$LW_CC_ROOT/.cache/cc/screen.lock" timeout -k 30 "$budget" \
    .venv/bin/python -u -m liteworld.cc.screen
