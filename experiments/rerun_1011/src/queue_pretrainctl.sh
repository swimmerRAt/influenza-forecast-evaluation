#!/bin/bash
# 리뷰 대응 R2: 사전학습 LSTM·DLinear (손실 13종 × 시드 0–4). 4개 프로세스, GPU 2장.
cd "$(dirname "$0")"
CUDA_VISIBLE_DEVICES=0 python3 -u pretrain_ctl.py lstm    0,1,2 _a > ../results/log_pretrainctl_lstm_a.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u pretrain_ctl.py lstm    3,4   _b > ../results/log_pretrainctl_lstm_b.txt 2>&1 &
CUDA_VISIBLE_DEVICES=0 python3 -u pretrain_ctl.py dlinear 0,1,2 _a > ../results/log_pretrainctl_dlinear_a.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u pretrain_ctl.py dlinear 3,4   _b > ../results/log_pretrainctl_dlinear_b.txt 2>&1 &
wait
echo "DONE_PRETRAINCTL $(date)"
