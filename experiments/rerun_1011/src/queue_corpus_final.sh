#!/bin/bash
# docs/protocol_1010_corpus_seeds.md §3·§4 — 최종 구성(기존 코퍼스 + 방법 3)의 구성원이 모두 학습되면 테스트를 한 번 계산한다.
cd "$(dirname "$0")"
L=../results/log_corpus
until grep -q "== DONE_G0" $L/queue_g0.txt && grep -q "== DONE_S59" $L/queue_s59split.txt \
   && grep -q "저장 →" $L/ext_final_nocross.txt && grep -q "저장 →" $L/ext_final_nomulti.txt; do sleep 120; done
echo "== final eval start $(date)"
CUDA_VISIBLE_DEVICES="" python3 -u eval_corpus.py kr_final base
CUDA_VISIBLE_DEVICES="" python3 -u eval_corpus.py ext_final base
echo "== final eval done $(date)"
