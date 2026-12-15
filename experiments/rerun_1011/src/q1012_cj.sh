#!/bin/bash
# 큰 코퍼스·공동 학습 팔 A1–A4 (docs/protocol_1012_corpus_joint.md): A_mse, 시드 0-4
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', ['A_mse'], proto='P1b_realtime', seeds=tuple(int(s) for s in '$3'.split(',')), tag='$4')"; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
lane cj1 "PP 0 cj_A1 0,1,2 ''" & lane cj2 "PP 0 cj_A1 3,4 _s34a" &
lane cj3 "PP 0 cj_A3 0,1,2 ''" & lane cj4 "PP 0 cj_A3 3,4 _s34a" &
lane cj5 "PP 1 cj_A2 0,1,2 ''" & lane cj6 "PP 1 cj_A2 3,4 _s34a" &
lane cj7 "PP 1 cj_A4 0,1,2 ''" & lane cj8 "PP 1 cj_A4 3,4 _s34a" &
wait; echo "CJ_DONE $(date '+%F %T')" > $L/CJ_DONE
