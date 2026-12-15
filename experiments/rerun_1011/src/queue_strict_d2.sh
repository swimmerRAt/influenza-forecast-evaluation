#!/bin/bash
# 엄격 재선택(2026-10-03): P1b 폴드별 tuning에서 F3·F4는 dropout 0.2를 고른다.
# 그 계열에서 D25 단계 A(교차변수 어텐션 제거 vs 다중스케일 제거)를 같은 규칙으로 다시 하고,
# F3·F4가 고른 구조를 전체 레시피(손실 5종 × 시드 0–4)로 학습한다.
cd "$(dirname "$0")"
REG="import improve_stage2 as S
S.VARIANTS['d2_nocross']=({}, dict(dropout=0.2, use_cross_var_attn=False))
S.VARIANTS['d2_nomulti']=({}, dict(dropout=0.2, use_multiscale_cnn=False))"
run() {  # $1=GPU $2=variant $3=losses $4=seeds $5=tag
  CUDA_VISIBLE_DEVICES=$1 python3 -u -c "$REG
S.run('$2', '$3'.split(','), proto='P1b_realtime', seeds=tuple(int(s) for s in '$4'.split(',')), tag='$5')"
}
run 0 d2_nocross A_mse 0,1,2 "" > ../results/log_strict_d2A_nocross.txt 2>&1 &
P0=$!
run 1 d2_nomulti A_mse 0,1,2 "" > ../results/log_strict_d2A_nomulti.txt 2>&1 &
P1=$!
wait $P0 $P1
W=$(python3 -c "
import sys; sys.argv=['x']
import d25_select as D, eval_ext as E, json
ctx=E._fold_ctx(); D.CANDS=('nocross','nomulti')
import pandas as pd
from train import RES
out={}
for v in D.CANDS:
    d=pd.read_csv(RES/f'preds_losszoo_P1b_realtime_s2_d2_{v}.csv'); d=d[(d.split=='val')&(d.condition=='A_mse')]
    e=d.groupby(D.KEYS).agg(y_true=('y_true','first'),y_pred=('y_pred','mean')).reset_index()
    e['z']=(e.y_pred-e.y_true).abs()/[ctx[(f,a)]['sd'] for f,a in zip(e.fold,e.age_group)]
    out[v]=e.groupby('fold').z.mean().to_dict()
json.dump(out, open(RES/'strict_d2_stageA.json','w'), indent=1)
w={f:min(D.CANDS,key=lambda v:out[v][f]) for f in ('F3','F4')}
print(' '.join(sorted(set(w.values()))))
" | tail -1)
echo "== F3·F4 선택: $W $(date)"
for v in $W; do
  V=d2_$v
  ( run 0 $V asym_mae_L2,C_pinball75 0,1,2 ""
    run 0 $V A_mse,asym_mae_L2,C_pinball75 3,4 _s34a ) > ../results/log_strict_${V}_g0.txt 2>&1 &
  G0=$!
  ( run 1 $V weight_hi_L0.4,asym_mae_L0.4 0,1,2 _b
    run 1 $V weight_hi_L0.4,asym_mae_L0.4 3,4 _s34b ) > ../results/log_strict_${V}_g1.txt 2>&1 &
  G1=$!
  wait $G0 $G1
done
echo "DONE_STRICT_D2 $(date)"
