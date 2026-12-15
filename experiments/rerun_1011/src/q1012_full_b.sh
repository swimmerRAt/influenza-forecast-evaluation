#!/bin/bash
# 폴드별 전면 선택 단계 B: full_select_stageA.json 의 승자 계열마다 손실 5종 × 시드 0-4 (이미 있는 조건은 이어받기로 건너뜀)
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
VS=$(python3 -c "import json; w=json.load(open('../results/full_select_stageA.json'))['winner']; print(' '.join(sorted({v.replace('peakaware_','') for v in w.values()})))")
echo "winners: $VS" > $L/full_b_winners.txt
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='P1b_realtime', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
J1="A_mse,asym_mae_L2,C_pinball75"; J3="weight_hi_L0.4,asym_mae_L0.4"
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
a=(); b=(); c=(); d=()
for V in $VS; do a+=("PP 0 $V $J1 0,1,2 ''"); b+=("PP 0 $V $J1 3,4 _s34a"); c+=("PP 1 $V $J3 0,1,2 _b"); d+=("PP 1 $V $J3 3,4 _s34b"); done
lane fb0a "${a[@]}" & lane fb0b "${b[@]}" & lane fb1a "${c[@]}" & lane fb1b "${d[@]}" &
wait; echo "FULL_B_DONE $(date '+%F %T')" > $L/FULL_B_DONE
