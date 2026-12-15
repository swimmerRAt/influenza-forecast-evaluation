#!/bin/bash
# run after the queue completes: 2026-27 F5 forecasts for both conditions, one model per process
cd "$(dirname "$0")/.."
PY=${PY:-python}
for c in nolag lag; do for m in PP-Former PatchTST TimeMixer TimeBridge iTransformer ModernTCN; do
  $PY weather_lag_20261209/predict_2026.py $c $m || exit 1; done; done
$PY weather_lag_20261209/compare_2026.py
