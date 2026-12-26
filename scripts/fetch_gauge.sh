#!/bin/bash
set -euo pipefail
export UV_CACHE_DIR="$PWD/.cache/uv"
mkdir -p .cache/cf
hash=$(python -c 'import json; print(json.load(open("configs/cf.json"))["robogauge"])')
if ! test -e .cache/cf/RoboGauge; then
    tmp=$(mktemp -d .cache/cf/robogauge.XXXXXXXX)
    curl -fsSL "https://codeload.github.com/wty-yy/RoboGauge/tar.gz/$hash" | tar xz --strip-components=1 -C "$tmp"
    mv "$tmp" .cache/cf/RoboGauge
fi
sha256sum -c results/cf/gauge_assets.sha256
uv pip install --python .venv/bin/python --target .cache/cf/deps -r configs/gauge.lock
