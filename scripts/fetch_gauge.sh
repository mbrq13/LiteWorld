#!/bin/bash
# Run from the repository root. Keep the official evaluator's older MuJoCo isolated.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --assets-only ]]; then
    echo "Usage: bash scripts/fetch_gauge.sh [--assets-only]" >&2
    exit 2
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
mkdir -p .cache/cf
hash=$(python -c 'import json; print(json.load(open("configs/cf.json"))["robogauge"])')
dest=.cache/cf/RoboGauge

check_tree() {
    PYTHONPATH="$PWD/src" python - "$1" <<'PY'
import sys
from pathlib import Path
from liteworld.cc.gauge import check_tree

check_tree(Path(sys.argv[1]))
PY
}

if [[ ! -e $dest ]]; then
    tmp=$(mktemp -d .cache/cf/robogauge.XXXXXXXX)
    trap 'rm -rf -- "$tmp"' EXIT
    curl -fsSL --retry 3 "https://codeload.github.com/wty-yy/RoboGauge/tar.gz/$hash" \
        | tar xz --strip-components=1 --no-same-owner -C "$tmp"
    check_tree "$tmp"
    mv -T "$tmp" "$dest"
    trap - EXIT
else
    check_tree "$dest"
fi
sha256sum --quiet -c results/cf/gauge_assets.sha256
echo "Verified RoboGauge $hash including policies, robot, terrain and meshes"
if [[ ${1:-} != --assets-only ]]; then
    uv pip install --python .venv/bin/python --target .cache/cf/deps -r configs/gauge.lock
fi
