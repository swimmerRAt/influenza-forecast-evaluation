#!/bin/bash
# 큰 코퍼스 팔 × 경보용 손실 (protocol_1012_corpus_joint.md §7)
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', ['weight_hi_L0.4','C_pinball75'], proto='P1b_realtime', seeds=tuple(int(s) for s in '$3'.split(',')), tag='$4')"; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
lane cl1 "PP 0 cj_A1 0,1,2 _hb" & lane cl2 "PP 0 cj_A1 3,4 _hb34" &
lane cl3 "PP 0 cj_A3 0,1,2 _hb" & lane cl4 "PP 0 cj_A3 3,4 _hb34" &
lane cl5 "PP 1 cj_A2 0,1,2 _hb" & lane cl6 "PP 1 cj_A2 3,4 _hb34" &
lane cl7 "PP 1 cj_A4 0,1,2 _hb" & lane cl8 "PP 1 cj_A4 3,4 _hb34" &
wait; echo "CJLOSS_DONE $(date '+%F %T')" > $L/CJLOSS_DONE
