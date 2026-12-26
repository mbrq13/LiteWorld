#!/usr/bin/env bash
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src"
run=.cache/recovery/refit
mkdir -p datasets "$run"/{results/recovery,runs/recovery}
for path in assets datasets configs docs results/v2 results/cf runs/cf runs/v2; do
    if [[ ! -e "$run/$path" && ! -L "$run/$path" ]]; then
        ln -s "$PWD/$path" "$run/$path"
    fi
done
cp results/recovery/protocol.sha256 "$run/results/recovery/"
cd "$run"
python -m liteworld.recovery all --hours "${1:-24}"
