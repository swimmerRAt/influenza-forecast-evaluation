#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=${PY:-python}
LOG=../results/logs/lag_p0_1105
mkdir -p "$LOG"
for model in patchtst colagnn ppformer; do
    echo "$(date '+%F %T') START $model" | tee -a "$LOG/queue.log"
    "$PY" -u lag_p0_train_1105.py "$model" > "$LOG/$model.log" 2>&1
    echo "$(date '+%F %T') DONE $model" | tee -a "$LOG/queue.log"
done
echo "$(date '+%F %T') ALL_DONE" | tee -a "$LOG/queue.log"
