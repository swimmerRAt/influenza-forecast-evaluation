#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
unset INFLU_SAVE_F5
PY=${PY:-python}
OUT=results/additional_1104/noanchor
mkdir -p "$OUT"
lane() {
  local arm="$1" seed
  for seed in 0 1 2 3 4; do
    # A1/s0 was started as the pilot in a separate session.
    if [[ "$arm" == 1 && "$seed" == 0 ]]; then continue; fi
    "$PY" -u src/additional_noanchor_1104.py "$arm" "$seed"
  done
}
for arm in 1 2 3 4; do
  lane "$arm" > "$OUT/lane_A${arm}.log" 2>&1 &
done
wait
echo "NOANCHOR_FINISHED $(date '+%F %T')"
