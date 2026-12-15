#!/bin/bash
# $1=GPU, $2=대기할 CUDA_VISIBLE_DEVICES 값, $3... = 실행할 명령
cd "$(dirname "$0")/.."
GPU="$1"; shift
while ps -eo cmd | grep -q "CUDA_VISIBLE_DEVICES=$GPU.*[r]un_ablations"; do sleep 30; done
sleep 20
exec env CUDA_VISIBLE_DEVICES=$GPU "$@"
