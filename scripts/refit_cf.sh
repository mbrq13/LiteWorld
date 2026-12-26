#!/usr/bin/env bash
# Isolate regenerated artifacts from the archived evidence and use the existing environment.
set -euo pipefail
export PYTHONPATH="$PWD/src"
export PATH="$PWD/.venv/bin:$PATH"
export MPLCONFIGDIR="$PWD/.cache/mpl"
run=.cache/cf/refit
mkdir -p datasets "$run"/{runs/cf,results/cf,.cache/cf}
for name in assets configs docs datasets runs/full runs/v2 results/final_protocol.json results/v2 .cache/cf/deps .cache/cf/RoboGauge; do
    if [[ ! -e "$run/$name" && ! -L "$run/$name" ]]; then
        ln -s "$PWD/$name" "$run/$name"
    fi
done
cp results/cf/{protocol,gauge_assets}.sha256 "$run/results/cf/"
cd "$run"
python -m liteworld.cf all --hours "${1:-12}" --refit
