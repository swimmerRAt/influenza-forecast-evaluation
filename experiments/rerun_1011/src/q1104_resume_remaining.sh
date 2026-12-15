#!/usr/bin/env bash
# Resume the 2026-11-04 exploratory jobs without repeating completed seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1
unset INFLU_SAVE_F5
PY=${PY:-python}
OUT=results/additional_1104
mkdir -p "$OUT/noanchor" "$OUT/external69"

echo "START $(date '+%F %T %Z') GPU=$CUDA_VISIBLE_DEVICES"
lane() {
  local arm="$1" seed file
  for seed in 0 1 2 3 4; do
    file="$OUT/noanchor/noanchor_A${arm}_s${seed}.csv"
    if [[ -s "$file" ]]; then
      echo "SKIP $file"
    else
      "$PY" -u src/additional_noanchor_1104.py "$arm" "$seed"
    fi
  done
}

pids=()
for arm in 1 2 3 4; do
  lane "$arm" > "$OUT/noanchor/resume_lane_A${arm}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if [[ "$failed" -ne 0 ]]; then
  echo "NOANCHOR_FAILED $(date '+%F %T %Z')"
  exit 1
fi
n=$(find "$OUT/noanchor" -maxdepth 1 -name 'noanchor_A*_s*.csv' | wc -l)
if [[ "$n" -ne 20 ]]; then
  echo "NOANCHOR_INCOMPLETE $n/20"
  exit 1
fi
"$PY" src/additional_noanchor_eval_1104.py > "$OUT/noanchor/evaluation.log" 2>&1
echo "NOANCHOR_EVALUATED $(date '+%F %T %Z')"

"$PY" -u src/additional_external69_1104.py > "$OUT/external69/training.log" 2>&1
"$PY" src/additional_external69_eval_1104.py > "$OUT/external69/evaluation.log" 2>&1
echo "EXTERNAL69_FINISHED $(date '+%F %T %Z')" >> "$OUT/external69/evaluation.log"
echo "ALL_FINISHED $(date '+%F %T %Z')"
