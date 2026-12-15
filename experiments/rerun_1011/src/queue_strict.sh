#!/bin/bash
# 엄격 재선택(리뷰 C2 대응, 2026-10-03): d3_nomulti 전체 레시피(손실 5종 × 시드 0–4) — d3_nocross 단계 B와 동일 구성
cd "$(dirname "$0")"
run() {  # $1=GPU $2=variant $3=losses $4=seeds $5=tag
  CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='P1b_realtime', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"
}
V=d3_nomulti
( run 0 $V asym_mae_L2,C_pinball75 0,1,2 ""
  run 0 $V A_mse,asym_mae_L2,C_pinball75 3,4 _s34a ) > ../results/log_strict_g0.txt 2>&1 &
G0=$!
( run 1 $V weight_hi_L0.4,asym_mae_L0.4 0,1,2 _b
  run 1 $V weight_hi_L0.4,asym_mae_L0.4 3,4 _s34b ) > ../results/log_strict_g1.txt 2>&1 &
G1=$!
wait $G0 $G1
echo "DONE_STRICT $(date)"
