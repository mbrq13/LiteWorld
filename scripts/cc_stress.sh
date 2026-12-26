#!/usr/bin/env bash
# Concurrent independent upstream Stress evaluations, one CPU per controller.
set -eu
export PYTHONPATH="$PWD/src"
mkdir -p .cache/cc
remaining=$(( ${LW_DEADLINE:-$(($(date +%s)+86400))} - $(date +%s) ))
((remaining>0)) || exit 124
run_stress() {
    timeout -k 20 "$remaining" taskset -c "$1" .venv/bin/python -u scripts/cc_gauge.py full \
        --name "${LW_STRESS_NAME:-stress01}" --policy "$2" --reuse-profile \
        >> ".cache/cc/$2.log" 2>&1
}
run_stress "${LW_CTS_CPU:-6}" cts100 &
cts=$!
run_stress "${LW_MOE_CPU:-7}" moe137 &
moe=$!
s=0
wait "$cts" || s=$?
wait "$moe" || s=$?
exit "$s"
