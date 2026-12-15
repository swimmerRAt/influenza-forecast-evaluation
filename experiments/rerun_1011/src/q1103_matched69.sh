#!/bin/bash
# JAEHONG Major 2: PatchTST·DLinear를 최종 PP-Former와 같은 69-system·4팔·5시드·목적함수로 학습. GPU 0만.
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0; L=../results/logs
PY=${PY:-python}
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$PY -u matched69_dl_1103.py $c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
for a in 1 2 3 4; do
  lane m69_$a "patchtst_vanilla $a C_pinball75" "dlinear $a C_pinball75" "patchtst_vanilla $a weight_hi_L0.4" "dlinear $a weight_hi_L0.4" &
done
wait; echo "M69_DONE $(date '+%F %T')" > $L/M69_DONE
