#!/bin/bash
# lane b1b 의 남은 작업을 비어 있는 GPU0 으로 옮김 (b1b 셸은 종료, 돌던 LSTM s3-4 는 그대로 완료)
cd "$(dirname "$0")"; export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1; L=../results/logs
PP() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='${6:-P1b_realtime}', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }
lane m0a "PP 0 d2_nomulti A_mse 0,1,2 ''" &
lane m0b "CUDA_VISIBLE_DEVICES=0 python3 -u loss_zoo.py P0_hindcast '' 0,1,2 '' A_mse" "CUDA_VISIBLE_DEVICES=0 python3 -u loss_zoo.py P1_realtime '' 0,1,2 '' A_mse" &
lane m0c "CUDA_VISIBLE_DEVICES=0 python3 -u peakaware_zoo.py P0_hindcast 0,1,2 A_mse" &
wait; echo "MOVED_DONE $(date '+%F %T')" > $L/MOVED_DONE
