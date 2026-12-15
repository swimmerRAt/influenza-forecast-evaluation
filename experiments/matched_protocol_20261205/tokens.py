"""Replay locked final PP checkpoints and measure their actual token choices."""
import os
import sys
from common import *
sys.path.insert(0,str(SOURCE))
import run_job as B
import torch
OUT=HERE/'summary'

def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    OUT.mkdir(exist_ok=True);rows=[];checks=[];fds={}
    folds={f.fold_id:f for f in B.T.make_folds(nested=True)}
    selections=[s for s in js(SOURCE/'selection_locked.json')['selections'] if s['model']=='PP-Former']
    for s in selections:
        for member in s['members']:
            folder=SOURCE/'jobs'/member;meta=js(folder/'complete.json')
            assert sha(folder/'model.pt')==meta['hashes']['model.pt']
            saved=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
            cfg=B.T.TrainConfig(**saved['config']);sc=B.T.Scaler.__new__(B.T.Scaler);sc.__dict__.update(saved['scaler'])
            model,_,mc=B.build(saved['job'],cfg,saved['n_groups']);model.load_state_dict(saved['state']);model.eval()
            assert not mc['use_cross_var_attn'] and not mc['use_revin']
            assert mc['peak_pool_weight']==.1 and mc['peak_residual_weight']==.1 and mc['peak_residual_scale']==.3
            fold=s['fold']
            if fold not in fds:
                fds[fold]=[(ai,B.T.FoldData(folds[fold],age,seq_len=16,lag_map=cfg.lag_map)) for ai,age in enumerate(B.T.AGE_GROUPS)]
            replay=B.predictions(model,fds[fold],sc,cfg,True,['test']).sort_values(KEY).reset_index(drop=True)
            original=pd.read_csv(folder/'predictions.csv');original=original[original.split.eq('test')].sort_values(KEY).reset_index(drop=True)
            pd.testing.assert_frame_equal(replay[KEY],original[KEY])
            error=np.abs(replay.y_pred-original.y_pred);maxerr=float(error.max());maxscaled=float((error/replay.sd).max())
            assert maxerr<1e-3 and maxscaled<1e-4,(member,maxerr,maxscaled)
            checks.append(dict(job=member,max_abs=maxerr,max_scaled=maxscaled,checkpoint_sha256=sha(folder/'model.pt')))
            for ai,fd in fds[fold]:
                origins=sorted(set(int(o) for h in range(1,5) for o in fd.test_targets(h)[0]))
                x=fd.window_at(np.array(origins));ages=np.full(len(x),ai,int)
                patch=B.T.patchify(torch.tensor(sc.tx(x,ages),dtype=torch.float32,device='cuda'),4,1)
                selected=patch[:,:,:,mc['delta_ili_idx']].mean(2).topk(2,dim=1).indices.cpu().numpy()
                for i,o in enumerate(origins):
                    for rank,token in enumerate(selected[i]):
                        rows.append(dict(fold=fold,age_group=fd.age,origin=str(pd.Timestamp(fd.dates[o]).date()),
                            job=member,weight=1/len(s['members']),rank=rank+1,patch=int(token),recent=int(token>=9)))
            print('Verified token replay',member,maxerr,flush=True)
    tokens=pd.DataFrame(rows);tokens.to_csv(OUT/'selected_tokens.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'token_checkpoint_replay.csv',index=False)
    key=['fold','age_group','origin'];tokens['weighted_recent']=tokens.recent*tokens.weight/2
    origins=tokens.groupby(key).weighted_recent.sum().rename('recent_fraction').reset_index()
    ctx=pd.read_csv(OUT/'phase_context.csv')[key+['phase_0.50']].drop_duplicates()
    assert not ctx.duplicated(key).any()
    origins=origins.merge(ctx,on=key,validate='one_to_one');origins.to_csv(OUT/'token_origin_metrics.csv',index=False)
    stats=[]
    for phase in ['all','rising','stable','falling']:
        g=origins if phase=='all' else origins[origins['phase_0.50']==phase]
        value=g.groupby(['fold','age_group']).recent_fraction.mean().groupby('fold').mean().mean()
        stats.append(dict(phase=phase,n_origin_age=len(g),recent_fraction=value,recent_pct=100*value))
    summary=pd.DataFrame(stats);summary.to_csv(OUT/'token_phase_summary.csv',index=False)
    lines=['| 유행 단계 | 최근 4개 패치 선택 비율 |','|---|---:|']
    lines += [f'| {r.phase} | {r.recent_pct:.2f}% |' for r in summary.itertuples() if r.phase!='all']
    (OUT/'TOKENS_KO.md').write_text('''# VIII절 최종 PP-Former의 실제 토큰 선택

각 최종 체크포인트의 scaler와 float32 GPU top-k를 재현하고 원 시험 예측과 대조하였다. 13개 중첩 패치 중 최근4개(index 9–12)의 선택 비율이다. 예측기간 중복을 제거한 원점×연령 단위에서 구성원별 가중치를 반영한 뒤 연령·폴드 동일 가중으로 집계하였다.

'''+ '\n'.join(lines)+'''

기존 74.7%, 42.4%, 33.3% 대신 위 수치를 사용한다. 이 비율은 최종 모델의 선택 양상이며 무작위·수준 선택보다 예측 성능이 우수하다는 증거 자체는 아니다.
''')
    dump(OUT/'token_checks.json',dict(passed=True,n_checkpoints=len(checks),horizon_deduplicated=True,
        ensemble_weights_respected=True,train_scalers_used=True,max_absolute_prediction_difference=max(c['max_abs'] for c in checks),
        completed=now(),code_sha256=sha(Path(__file__))))
    print(summary.to_string(index=False))

if __name__=='__main__':main()
