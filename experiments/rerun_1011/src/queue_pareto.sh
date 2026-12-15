#!/bin/bash
# GPU0 ablation 종료를 기다렸다가 파레토 실험(peak 손실 가중치 민감도) 실행
cd "$(dirname "$0")/.."
while ps -eo cmd | grep -q 'CUDA_VISIBLE_DEVICES=0.*[r]un_ablations'; do sleep 30; done
CFG=$(cat results/ABLATION_CONFIG.json)
exec env CUDA_VISIBLE_DEVICES=0 python3 -u src/pareto.py "$CFG" peak_area_weight 0
