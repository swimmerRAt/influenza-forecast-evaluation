#!/bin/bash
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
python3 src/loss_zoo.py P0_hindcast "" 0,1,2                    > results/log_losszoo_P0.txt 2>&1
python3 src/loss_zoo.py P0_hindcast patchtst_vanilla 0,1,2 _tst > results/log_losszoo_P0_tst.txt 2>&1
echo P0_ALLDONE
