#!/bin/bash
# D25 드라이버: 단계 A 종료 대기 → 규칙 선택 → 단계 B(손실 5종 × 시드 0–4) → 새 기준 ablation
# 사용: nohup bash src/queue_d25.sh <stageA_pid1> <stageA_pid2> > results/log_d25_driver.txt 2>&1 &
cd "$(dirname "$0")"
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
echo "== 단계 A 종료 $(date)"

W=$(python3 d25_select.py | tail -1)
echo "== 선택: $W"
if [ "$W" = "TIE" ] || [ -z "$W" ]; then echo "동점 또는 오류 — 사람 판단 필요, 중단"; exit 1; fi
V="d3_$W"

run() {  # $1=GPU $2=variant $3=losses(csv) $4=seeds(csv) $5=tag
  CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='P1b_realtime', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"
}

# 단계 B — A_mse 시드 0·1·2는 단계 A 파일에 이미 있다
( run 0 $V asym_mae_L2,C_pinball75 0,1,2 ""
  run 0 $V A_mse,asym_mae_L2,C_pinball75 3,4 _s34a
  run 0 ${V}_noanchor A_mse 0,1,2 ""
  run 0 ${V}_nopool   A_mse 0,1,2 "" ) > ../results/log_d25B_g0.txt 2>&1 &
G0=$!
( run 1 $V weight_hi_L0.4,asym_mae_L0.4 0,1,2 _b
  run 1 $V weight_hi_L0.4,asym_mae_L0.4 3,4 _s34b
  run 1 d3_coreonly  A_mse 0,1,2 ""
  run 1 ${V}_nopre   A_mse 0,1,2 "" ) > ../results/log_d25B_g1.txt 2>&1 &
G1=$!
wait $G0 $G1
echo "DONE_D25 $(date)"
