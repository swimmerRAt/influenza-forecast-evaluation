#!/bin/bash
# 폴드별 전면 선택 단계 A: 26주 후보 4계열 A_mse 시드 0-2 (docs/protocol_1011_perfold_full.md)
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='P1b_realtime', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
lane fa0 "PP 0 d3_nocross_L26 A_mse 0,1,2 ''" "PP 0 d2_nocross_L26 A_mse 0,1,2 ''" &
lane fa1 "PP 1 d3_nomulti_L26 A_mse 0,1,2 ''" "PP 1 d2_nomulti_L26 A_mse 0,1,2 ''" &
wait; echo "FULL_A_DONE $(date '+%F %T')" > $L/FULL_A_DONE
