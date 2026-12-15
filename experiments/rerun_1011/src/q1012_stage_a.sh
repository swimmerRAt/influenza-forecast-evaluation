#!/bin/bash
# 1012 재실행 묶음 1: 주결과(a) + 선택 재확인(a') + 절제 학습(B1) + CPU 기준선. RERUN_PLAN.md §7–8.
# 같은 출력 파일(variant+tag)을 쓰는 작업은 반드시 같은 레인에서 순차 실행한다.
cd "$(dirname "$0")"
export INFLU_SAVE_F5=1 PYTHONUNBUFFERED=1
L=../results/logs; mkdir -p $L
PP() {  # $1=GPU $2=variant $3=losses $4=seeds $5=tag $6=proto
  CUDA_VISIBLE_DEVICES=$1 python3 -u -c "
import improve_stage2 as S
S.run('$2', '$3'.split(','), proto='${6:-P1b_realtime}', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
J1="A_mse,asym_mae_L2,C_pinball75"; J3="weight_hi_L0.4,asym_mae_L0.4"
Vj() { case $3 in 1) PP $1 $2 $J1 0,1,2 "";; 2) PP $1 $2 $J1 3,4 _s34a;; 3) PP $1 $2 $J3 0,1,2 _b;; 4) PP $1 $2 $J3 3,4 _s34b;; esac; }
lane() { local name=$1; shift; ( for c in "$@"; do echo "== $(date '+%F %T') START $c"; eval "$c"; echo "== $(date '+%F %T') END $c rc=$?"; done ) > $L/lane_$name.txt 2>&1; }

lane g0a "Vj 0 d3_nocross 1" "Vj 0 d3_amp 1" "Vj 0 d3_nocross 3" "Vj 0 d3_amp 3" &
lane g0b "CUDA_VISIBLE_DEVICES=0 python3 -u loss_zoo.py P1b_realtime '' 0,1,2" \
         "CUDA_VISIBLE_DEVICES=0 python3 -u -c 'import more_seeds as M; [M.run(f, proto=\"P1b_realtime\", seeds=(3,4), tag=\"_p1b\") for f in M.DL]'" \
         "Vj 0 d3_nocross 2" "Vj 0 d3_amp 2" "Vj 0 d3_log_L26 2" &
lane g0c "CUDA_VISIBLE_DEVICES=0 python3 -u peakaware_zoo.py P1_realtime 0,1,2 A_mse" \
         "PP 0 drop3 A_mse 0,1,2 '' P1_realtime" "PP 0 ema A_mse 0,1,2 '' P1_realtime" "PP 0 ema_drop3 A_mse 0,1,2 '' P1_realtime" \
         "CUDA_VISIBLE_DEVICES=0 python3 -u loss_zoo.py P1b_realtime patchtst_vanilla 0,1,2 _tst" \
         "PP 0 d3_nocross_noanchor A_mse 0,1,2 ''" "PP 0 d3_nocross_nopool A_mse 0,1,2 ''" &
lane g1a "Vj 1 d3_nomulti 1" "Vj 1 d3_log_L26 1" "Vj 1 d3_nomulti 3" "Vj 1 d3_log_L26 3" &
lane g1b "CUDA_VISIBLE_DEVICES=1 python3 -u colagnn_run.py P1b_realtime" \
         "CUDA_VISIBLE_DEVICES=1 python3 -u -c 'import timesnet_wrap as MT; MT.register(); import loss_zoo as LZ; LZ.main((\"timesnet\",\"timesnet_w\"), (0,1,2,3,4), \"P1b_realtime\", conds=[\"A_mse\"], tag=\"_tn\")'" \
         "Vj 1 d3_nomulti 2" "Vj 1 d3_nomulti 4" "Vj 1 d3_nocross 4" &
lane g1c "Vj 1 d3_amp 4" "Vj 1 d3_log_L26 4" "PP 1 d3_coreonly A_mse 0,1,2 ''" "PP 1 d3_nocross_nopre A_mse 0,1,2 ''" "PP 1 drop3 A_mse 0,1,2 ''" &
lane cpu "OMP_NUM_THREADS=8 python3 -u tune_baselines.py" "python3 -u baselines_rt.py P1b_realtime" "python3 -u strict_baselines.py" \
         "python3 baselines_rt.py P0_hindcast persistence,drift,seasonal_naive,hist_avg,ridge,ridge_anchor,lightgbm,lightgbm_anchor,ridge_anchor_tuned,lightgbm_tuned,lightgbm_anchor_tuned,sarima" \
         "python3 baselines_rt.py P1_realtime persistence,drift,seasonal_naive,hist_avg,ridge,ridge_anchor,lightgbm,lightgbm_anchor,ridge_anchor_tuned,lightgbm_tuned,lightgbm_anchor_tuned,sarima" &
lane fm "HF_HUB_OFFLINE=1 ${PY_FM:-python} fm_zeroshot.py predict chronos_bolt" \
        "HF_HUB_OFFLINE=1 ${PY_FM_MOIRAI:-python} fm_zeroshot.py predict moirai" &
wait
echo "ALL_DONE_STAGE_A $(date '+%F %T')" > $L/STAGE_A_DONE
