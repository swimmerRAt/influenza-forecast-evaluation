#!/bin/bash
cd "$(dirname "$0")/.."
GPU="$1"; NAMES="$2"; CFG=$(cat results/ABLATION_CONFIG.json)
while ps -eo cmd | grep -qE "CUDA_VISIBLE_DEVICES=$GPU.*([r]un_ablations|[s]weep5.py|[p]areto.py)"; do sleep 30; done
sleep 20
exec env CUDA_VISIBLE_DEVICES=$GPU python3 -u src/ablation_focus.py "$CFG" "$NAMES" 0,1,2,3,4
