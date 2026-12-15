#!/bin/bash
# docs/protocol_1010_corpus_seeds.md §2 — 한국 단계 A(base·age)가 모두 끝나면 판정만 실행한다(추가 학습 없음).
cd "$(dirname "$0")"
L=../results/log_corpus
until grep -q "== stageA base done" $L/queue_g0.txt && grep -q "== stageA age done" $L/queue_g1.txt; do sleep 60; done
echo "== judge start $(date)"
CUDA_VISIBLE_DEVICES="" python3 -u eval_corpus.py stage_a
echo "== judge done $(date)"
