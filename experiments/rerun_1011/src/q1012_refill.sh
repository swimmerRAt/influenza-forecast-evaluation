#!/bin/bash
# 11:43 저장 코드 오류로 종료한 작업 재실행 (이어받기: 완료된 조건은 건너뜀)
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='${6:-P1b_realtime}', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
J1="A_mse,asym_mae_L2,C_pinball75"; J3="weight_hi_L0.4,asym_mae_L0.4"
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
REG="import improve_stage2 as S
S.VARIANTS['ps_lam005']=({}, {**dict(S.VARIANTS['d3_nocross'][1]), 'peak_pool_weight':0.05})"
lane r0a "PP 0 d3_nocross $J1 0,1,2 ''" "PP 0 d3_amp $J1 0,1,2 ''" "PP 0 d3_amp $J3 3,4 _s34b" &
lane r0b "PP 0 d3_nomulti $J1 0,1,2 ''" "CUDA_VISIBLE_DEVICES=0 python3 -u peakaware_zoo.py P1_realtime 0,1,2 A_mse" \
         "CUDA_VISIBLE_DEVICES=0 python3 -u -c \"\$REG
S.run('ps_lam005', ['A_mse'], proto='P1b_realtime', seeds=(0,1,2), tag='')\"" &
wait; echo "REFILL_DONE $(date '+%F %T')" > $L/REFILL_DONE
