#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src"
export LW_CC_ROOT="${LW_CC_ROOT:-$PWD/.cache/cc/reproduction}"
mkdir -p .cache/cc "$LW_CC_ROOT/.cache/cc"
remaining=$(( ${LW_DEADLINE:-$(($(date +%s)+86400))} - $(date +%s) ))
((remaining>0)) || exit 124
flock -n "$LW_CC_ROOT/.cache/cc/study.lock" timeout -k 20 "$remaining" \
    .venv/bin/python -u -m liteworld.cc.study "$@"
