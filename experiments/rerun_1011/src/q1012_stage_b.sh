#!/bin/bash
# 1012 재실행 묶음 2: B3 사전학습 대조, C1 dropout 재선택(①②), C2 P0/P1 A_mse, C6 d3_L26. RERUN_PLAN.md §7.
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.VARIANTS.setdefault('d2_nocross', ({}, dict(dropout=0.2, use_cross_var_attn=False)))
S.VARIANTS.setdefault('d2_nomulti', ({}, dict(dropout=0.2, use_multiscale_cnn=False)))
S.run('$2', '$3'.split(','), proto='${6:-P1b_realtime}', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
lane b0a "CUDA_VISIBLE_DEVICES=0 python3 -u pretrain_ctl.py lstm 0 _s0" "CUDA_VISIBLE_DEVICES=0 python3 -u pretrain_ctl.py dlinear 0,1,2 _a" &
lane b0b "CUDA_VISIBLE_DEVICES=0 python3 -u pretrain_ctl.py lstm 2 _s2" "CUDA_VISIBLE_DEVICES=0 python3 -u peakaware_zoo.py P1b_realtime 0,1,2 A_mse" "PP 0 d3_L26 A_mse 0,1,2 ''" &
lane b1a "CUDA_VISIBLE_DEVICES=1 python3 -u pretrain_ctl.py lstm 1 _s1" "CUDA_VISIBLE_DEVICES=1 python3 -u pretrain_ctl.py dlinear 3,4 _b" "PP 1 d2_nocross A_mse 0,1,2 ''" &
lane b1b "CUDA_VISIBLE_DEVICES=1 python3 -u pretrain_ctl.py lstm 3,4 _b" "PP 1 d2_nomulti A_mse 0,1,2 ''" \
         "CUDA_VISIBLE_DEVICES=1 python3 -u loss_zoo.py P0_hindcast '' 0,1,2 '' A_mse" "CUDA_VISIBLE_DEVICES=1 python3 -u loss_zoo.py P1_realtime '' 0,1,2 '' A_mse" \
         "CUDA_VISIBLE_DEVICES=1 python3 -u peakaware_zoo.py P0_hindcast 0,1,2 A_mse" &
wait; echo "STAGE_B_DONE $(date '+%F %T')" > $L/STAGE_B_DONE
