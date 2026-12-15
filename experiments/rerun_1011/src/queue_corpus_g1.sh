#!/bin/bash
# docs/protocol_1010_corpus_seeds.md — GPU 1: 단계 A 설계 A(age, A_mse, 시드 0–4) → 방법 3 기존 코퍼스 시드 5–9 (d3_nomulti)
cd "$(dirname "$0")"
L5=A_mse,asym_mae_L2,C_pinball75,weight_hi_L0.4,asym_mae_L0.4
echo "== start $(date)"
CUDA_VISIBLE_DEVICES=1 python3 -u pp_corpus.py age d3_nocross A_mse 0,1,2,3,4
CUDA_VISIBLE_DEVICES=1 python3 -u pp_corpus.py age d3_nomulti A_mse 0,1,2,3,4
echo "== stageA age done $(date)"
CUDA_VISIBLE_DEVICES=1 python3 -u pp_corpus.py base d3_nomulti $L5 5,6,7,8,9 _s59
echo "== DONE_G1 $(date)"
