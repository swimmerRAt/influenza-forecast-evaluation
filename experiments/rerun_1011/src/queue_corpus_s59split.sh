#!/bin/bash
# docs/protocol_1010_corpus_seeds.md — 설계 A 미채택 뒤 방법 3(기존 코퍼스) d3_nomulti 시드 5–9를 두 GPU로 나눈다.
#   GPU1: A_mse·asym_mae_L2·C_pinball75 (tag _s59, 이미 저장된 시드는 건너뜀)
#   GPU0: weight_hi_L0.4·asym_mae_L0.4 (tag _s59b) — GPU0 큐(d3_nocross 시드 5–9)가 끝난 뒤 시작
cd "$(dirname "$0")"
L=../results/log_corpus
( CUDA_VISIBLE_DEVICES=1 python3 -u pp_corpus.py base d3_nomulti A_mse,asym_mae_L2,C_pinball75 5,6,7,8,9 _s59 > $L/s59_nomulti_g1.txt 2>&1 ) &
( until grep -q "== DONE_G0" $L/queue_g0.txt; do sleep 60; done
  CUDA_VISIBLE_DEVICES=0 python3 -u pp_corpus.py base d3_nomulti weight_hi_L0.4,asym_mae_L0.4 5,6,7,8,9 _s59b > $L/s59_nomulti_g0.txt 2>&1 ) &
wait
echo "== DONE_S59 $(date)"
