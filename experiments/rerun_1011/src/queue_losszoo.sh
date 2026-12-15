#!/bin/bash
# 손실 대조 실험: 주 프로토콜(P1 실시간) → 보조(P0 사후적합)
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${1:-1}
python3 src/loss_zoo.py P1_realtime "" 0,1,2   > results/log_losszoo_P1.txt 2>&1
python3 src/loss_zoo.py P0_hindcast "" 0,1,2   > results/log_losszoo_P0.txt 2>&1
echo DONE
