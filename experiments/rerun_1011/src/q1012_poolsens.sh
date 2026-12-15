#!/bin/bash
# 1012 풀링 상수 민감도 (논문 VI-D): 절제표와 같은 기준(d3_nocross, A_mse, 시드 0-2), 상수 하나씩 변경.
# 결과로 상수를 바꾸지 않는다(사전 약속: 보고만).
cd "$(dirname "$0")"; export PYTHONUNBUFFERED=1; L=../results/logs; mkdir -p $L
REG="import improve_stage2 as S
base=dict(S.VARIANTS['d3_nocross'][1])
for n,kw in {'ps_lam005':dict(peak_pool_weight=0.05),'ps_lam020':dict(peak_pool_weight=0.2),
             'ps_mu000':dict(peak_residual_scale=0.0),'ps_mu010':dict(peak_residual_scale=1.0),
             'ps_rankeq':dict(peak_rank_mode='equal'),'ps_top1':dict(peak_rank_mode='top1')}.items():
    S.VARIANTS[n]=({}, {**base, **kw})"
( for V in ps_lam005 ps_lam020 ps_mu000 ps_mu010 ps_rankeq ps_top1; do
  echo "== $(date '+%F %T') START $V"
  CUDA_VISIBLE_DEVICES=${GPU:-1} python3 -u -c "$REG
S.run('$V', ['A_mse'], proto='P1b_realtime', seeds=(0,1,2), tag='')"
  echo "== $(date '+%F %T') END $V rc=$?"
done ) > $L/lane_poolsens.txt 2>&1
