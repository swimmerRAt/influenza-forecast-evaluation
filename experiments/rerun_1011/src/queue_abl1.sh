#!/bin/bash
cd "$(dirname "$0")/.."
while ps -eo cmd | grep -q '[s]weep4.py'; do sleep 30; done
CFG=$(cat results/ABLATION_CONFIG.json)
G1=$(cat results/_abl_group1.txt)
exec env CUDA_VISIBLE_DEVICES=1 python3 -u src/run_ablations.py "$CFG" "$G1" 0,1
