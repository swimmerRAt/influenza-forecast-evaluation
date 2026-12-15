#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/additional_1104/noanchor
PY=${PY:-python}
for _ in $(seq 1 480); do
  n=$(find "$OUT" -maxdepth 1 -name 'noanchor_A*_s*.csv' | wc -l)
  if [[ "$n" -eq 20 ]]; then
    "$PY" src/additional_noanchor_eval_1104.py > "$OUT/evaluation.log" 2>&1
    echo "EVALUATED $(date '+%F %T')" >> "$OUT/evaluation.log"
    exit 0
  fi
  sleep 60
done
echo "TIMED_OUT with $n/20 files" > "$OUT/evaluation.log"
exit 1
