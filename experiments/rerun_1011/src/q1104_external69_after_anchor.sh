#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
unset INFLU_SAVE_F5
PY=${PY:-python}
OUT=results/additional_1104/external69
mkdir -p "$OUT"
for _ in $(seq 1 600); do
  n=$(find results/additional_1104/noanchor -maxdepth 1 -name 'noanchor_A*_s*.csv' | wc -l)
  if [[ "$n" -eq 20 ]]; then break; fi
  sleep 60
done
if [[ "$n" -ne 20 ]]; then
  echo "No-anchor run incomplete after 10 hours: $n/20" >&2
  exit 1
fi
"$PY" -u src/additional_external69_1104.py > "$OUT/training.log" 2>&1
"$PY" src/additional_external69_eval_1104.py > "$OUT/evaluation.log" 2>&1
echo "EXTERNAL69_FINISHED $(date '+%F %T')" >> "$OUT/evaluation.log"
