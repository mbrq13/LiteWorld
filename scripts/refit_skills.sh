#!/usr/bin/env bash
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src"
run=.cache/skills/refit
mkdir -p datasets "$run"/{results/skills,runs/skills,.cache/cf}
for path in assets datasets configs docs scripts src results/cf results/v2 results/recovery runs/cf runs/v2 runs/recovery .cache/cf/RoboGauge .cache/cf/deps; do
    if [[ ! -e "$run/$path" && ! -L "$run/$path" ]]; then
        ln -s "$PWD/$path" "$run/$path"
    fi
done
cp results/skills/{protocol,impulse}.sha256 "$run/results/skills/"
cd "$run"
python -m liteworld.skills all --hours "${1:-24}"
