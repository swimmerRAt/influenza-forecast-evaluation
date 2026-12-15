#!/bin/bash
# ablation을 2개 GPU로 분할 실행. 사용: bash src/launch_ablations.sh '<base_cfg_json>' <seeds>
set -e
CFG="${1:-{}}"; SEEDS="${2:-0,1,2}"
cd "$(dirname "$0")/.."
ALL=$(python3 -c "import sys;sys.path.insert(0,'src');from run_ablations import ABLATIONS;print(','.join(ABLATIONS))")
IFS=',' read -ra A <<< "$ALL"
N=${#A[@]}; HALF=$(( (N+1)/2 ))
G0=$(IFS=,; echo "${A[*]:0:$HALF}")
G1=$(IFS=,; echo "${A[*]:$HALF}")
echo "GPU0 ($HALF개): $G0"
echo "GPU1 ($((N-HALF))개): $G1"
setsid nohup env CUDA_VISIBLE_DEVICES=0 python3 -u src/run_ablations.py "$CFG" "$G0" "$SEEDS" \
  > results/log_abl0.txt 2>&1 < /dev/null &
setsid nohup env CUDA_VISIBLE_DEVICES=1 python3 -u src/run_ablations.py "$CFG" "$G1" "$SEEDS" \
  > results/log_abl1.txt 2>&1 < /dev/null &
echo "실행 시작 — results/log_abl0.txt, results/log_abl1.txt"
