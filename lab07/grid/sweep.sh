#!/bin/bash
source "_common_" 2>/dev/null
source "grid/common_submit.sh"

declare -A STEPS_MAP=(
    [960]=10000
    [3840]=680
    [15360]=42
    [49152]=4
)
L_LIST=(960 3840 15360 49152)
WORKERS=(1 2 4 8 12 16 24 32 48)
export ISING_SEED=42
export ISING_REPEATS=3

LOG="grid/submitted_jobs.txt"
mkdir -p grid output

{
    echo "# $(date -Iseconds) grid Ising sweep (multi-L)"
} >>"$LOG"

for L in "${L_LIST[@]}"; do
    MCS_STEPS="${STEPS_MAP[$L]}"
    for p in "${WORKERS[@]}"; do
        if (( L % p != 0 )); then
            continue
        fi
        echo "######## submit L=${L} steps=${MCS_STEPS} P=${p} ########"
        job_id=$(submit_ising_job "$L" "$p" "$MCS_STEPS")
        echo "${job_id} L=${L} steps=${MCS_STEPS} P=${p}" | tee -a "$LOG"
    done
done

echo "Zgłoszono joby. Lista: $LOG"