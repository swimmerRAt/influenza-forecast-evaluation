#!/bin/bash
# S2 단계 B: d2 단계 A(A_mse 시드 0–2) 종료 대기 → F2·F3(P1b D9에서 dropout 0.2를 고른 폴드)의 구조 승자를 전체 레시피로 학습
cd "$(dirname "$0")"
until [ "$(grep -c 완료 ../results/log_strict_d2A_nocross.txt)" -ge 3 ] && [ "$(grep -c 완료 ../results/log_strict_d2A_nomulti.txt)" -ge 3 ] && ! pgrep -f "d2_no.*A_mse" >/dev/null; do sleep 60; done
sleep 30
W=$(python3 -c "
import eval_ext as E, strict_eval as S, json
from train import RES
ctx=E._fold_ctx(); t,w=S.stage_a('d2',ctx)
json.dump(dict(scores=t.round(4).to_dict(),winner=w),open(RES/'strict_d2_stageA.json','w'),indent=1)
print(' '.join(sorted({w['F2'],w['F3']})).replace('peakaware_',''))
" | tail -1)
echo "== F2·F3 d2 구조 선택: $W $(date)"
REG="import improve_stage2 as S
S.VARIANTS['d2_nocross']=({}, dict(dropout=0.2, use_cross_var_attn=False))
S.VARIANTS['d2_nomulti']=({}, dict(dropout=0.2, use_multiscale_cnn=False))"
run() { CUDA_VISIBLE_DEVICES=$1 python3 -u -c "$REG
S.run('$2', '$3'.split(','), proto='P1b_realtime', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"; }
for V in $W; do
  ( run 0 $V asym_mae_L2,C_pinball75 0,1,2 ""
    run 0 $V A_mse,asym_mae_L2,C_pinball75 3,4 _s34a ) > ../results/log_strict_${V}_g0.txt 2>&1 &
  G0=$!
  ( run 1 $V weight_hi_L0.4,asym_mae_L0.4 0,1,2 _b
    run 1 $V weight_hi_L0.4,asym_mae_L0.4 3,4 _s34b ) > ../results/log_strict_${V}_g1.txt 2>&1 &
  G1=$!
done
wait
echo "DONE_STRICT_D2B $(date)"
