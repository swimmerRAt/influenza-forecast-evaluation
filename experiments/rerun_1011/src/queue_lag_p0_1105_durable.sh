#!/usr/bin/env bash
# Durable GPU-0 queue for the P0/P1b four-model comparison.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
PY=${PY:-python}
LOG=../results/logs/lag_p0_1105
mkdir -p "$LOG"
exec >> "$LOG/queue_service.log" 2>&1

run_one() {
    local name=$1
    shift
    printf '%s START %s\n' "$(date '+%F %T')" "$name"
    "$PY" -u lag_p0_train_1105.py "$@" >> "$LOG/$name.log" 2>&1
    printf '%s DONE %s\n' "$(date '+%F %T')" "$name"
}

names=(patchtst colagnn ppformer_A1 ppformer_A2 ppformer_A3 ppformer_A4)
pids=()
run_one patchtst patchtst & pids+=("$!")
run_one colagnn colagnn & pids+=("$!")
for arm in 1 2 3 4; do
    run_one "ppformer_A$arm" ppformer --arm "$arm" & pids+=("$!")
done
"$PY" -u lag_p0_watch_1105.py >> "$LOG/watch.log" 2>&1 &
watch_pid=$!

failed=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        printf '%s FAILED %s\n' "$(date '+%F %T')" "${names[$i]}"
        failed=1
    fi
done
if ! wait "$watch_pid"; then
    printf '%s FAILED evaluation watcher\n' "$(date '+%F %T')"
    failed=1
fi
if (( failed )); then
    echo 'P0_LAG_QUEUE_FAILED'
    exit 1
fi
echo 'P0_LAG_QUEUE_COMPLETE'
