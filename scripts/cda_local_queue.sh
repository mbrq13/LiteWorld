#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    calibration|authority|timing|pilot|early_force|residual) phase=$1 ;;
    *) echo 'Expected a registered campaign phase' >&2; exit 2 ;;
esac
[[ ${2:-} =~ ^[a-zA-Z0-9_.-]+$ ]]
[[ ${3:-} == orca_session_id:* ]]
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
config="configs/cda_${phase}_queue.json"
budget=(--campaign-state runs/cda/phase-calibration/state.json)
if [[ $phase == calibration ]]; then
    config=configs/cda_calibration.json
    budget=()
fi
exec .venv/bin/python -m liteworld.campaign.watchdog "$config" "runs/cda/$2" \
    "${budget[@]}" \
    --orca "${ORCA_CLI_COMMAND:?Orca session required}" --recipient "$3" "${@:4}"
