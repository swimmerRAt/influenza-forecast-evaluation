#!/bin/bash
# JAEHONG판 Major 3: 69-system 최종 조건에서 peak-token 경로 완전 제거(pooling OFF + residual 0) 절제.
# 최종안과 같은 4개 팔(A1–A4) × 시드 0–4 × 손실 {C_pinball75(점예측), weight_hi_L0.4(경보)}.
# GPU 0만 사용한다(공용 서버). 손실별로 tag를 나눠 동시 쓰기를 막는다.
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0; L=../results/logs
PP() { python -u -c "
import improve_stage2 as S
S.run('$1', ['$2'], proto='P1b_realtime', seeds=(0,1,2,3,4), tag='$3')"; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
for a in 1 2 3 4; do
  lane np${a}q "PP cj_A${a}_nopeak C_pinball75 _q75" &
  lane np${a}h "PP cj_A${a}_nopeak weight_hi_L0.4 _hb" &
done
wait; echo "NOPEAK69_DONE $(date '+%F %T')" > $L/NOPEAK69_DONE
