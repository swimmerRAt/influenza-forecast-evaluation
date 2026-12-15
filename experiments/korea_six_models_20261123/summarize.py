"""Common-cohort reporting after a validation-only selection lock."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from plan import MODELS,FOLDS

ROOT=Path(__file__).resolve().parent
KEY=['fold','split','age_group','horizon','date']
GRID=np.round(np.arange(.8,1.401,.02),2)


def macro(d,col='ae'):
    return float(d.groupby(['fold','age_group','horizon'])[col].mean().groupby('fold').mean().mean())


def paired_bootstrap(pred,reps=2000):
    """Pair entire weekly age/horizon cross-sections within each test season.

    Circular moving-block bootstrap, fixed four seasons, conditional on locked
    trained ensembles. Pointwise CIs, not a claim about independent new years.
    """
    arrays={}
    for fold in FOLDS:
        g=pred[pred.fold==fold]
        p=g.pivot(index='date',columns=['model','age_group','horizon'],values='ae_cal')
        arrays[fold]={m:p[m].to_numpy() for m in MODELS}
    rows=[]
    for block in [4,8]:
        rng=np.random.default_rng(11323+block)
        draws={m:np.zeros(reps) for m in MODELS if m!='PP-Former'}
        for fold,models in arrays.items():
            n=len(models['PP-Former'])
            starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
            ix=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
            ref=models['PP-Former']
            for m in draws:
                delta=models[m]-ref
                draws[m]+=np.nanmean(np.nanmean(delta[ix],axis=1),axis=1)/len(FOLDS)
        for m,d in draws.items():
            observed=macro(pred[pred.model==m],'ae_cal')-macro(pred[pred.model=='PP-Former'],'ae_cal')
            rows.append(dict(comparator=m,block_weeks=block,delta_smae_comparator_minus_pp=observed,
                             lower95=float(np.quantile(d,.025)),upper95=float(np.quantile(d,.975)),replicates=reps))
    return pd.DataFrame(rows)


def summarize():
    lock=json.loads((ROOT/'selection_locked.json').read_text())
    base=pd.read_csv(ROOT/'inputs/preds_baselines_P1b_realtime.csv')
    keep=base[(base.model=='persistence')&(base.split=='test')][KEY].drop_duplicates()
    keep['date']=pd.to_datetime(keep.date).dt.strftime('%Y-%m-%d')
    assert len(keep)==4690
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    parts=[];calibration=[];configs=[]
    for selection in lock['selections']:
        ds=[]
        for member in selection['members']:
            folder=ROOT/'jobs'/member
            assert (folder/'evaluation_complete.json').exists(),member
            ds.append(pd.read_csv(folder/'predictions.csv'))
        raw=pd.concat(ds,ignore_index=True)
        assert (raw.groupby(KEY).size()==len(ds)).all()
        assert (raw.groupby(KEY)[['y_true','sd','high_threshold']].nunique()==1).all().all()
        e=raw.groupby(KEY,as_index=False).agg(y_true=('y_true','first'),sd=('sd','first'),
             high_threshold=('high_threshold','first'),y_pred=('y_pred','mean'))
        scales={}
        for h,g in e[e.split=='cal'].groupby('horizon'):
            scores=[((k*g.y_pred-g.y_true).abs()/g.sd).groupby(g.age_group).mean().mean() for k in GRID]
            scales[h]=float(GRID[int(np.argmin(scores))])
            calibration.append(dict(model=selection['model'],fold=selection['fold'],horizon=h,k=scales[h]))
        assert set(scales)=={1,2,3,4}
        test=e[e.split=='test'].merge(keep,on=KEY,how='inner',validate='one_to_one')
        assert len(test)==len(keep[keep.fold==selection['fold']])
        test['model']=selection['model'];test['members']=len(ds)
        test['pred_cal']=test.y_pred*test.horizon.map(scales)
        test['ae_raw']=(test.y_pred-test.y_true).abs()/test.sd
        test['ae_cal']=(test.pred_cal-test.y_true).abs()/test.sd
        parts.append(test)
        configs.append({k:v for k,v in selection.items() if k!='members'}|{'members':len(ds)})
    pred=pd.concat(parts,ignore_index=True)
    assert pred.groupby('model').size().eq(4690).all()
    assert len(pred)==4690*6
    assert not pred.duplicated(['model']+KEY).any()
    for key in ['y_true','sd']:
        assert pred.groupby(KEY)[key].nunique().eq(1).all()
    rows=[dict(model=m,smae_raw=macro(pred[pred.model==m],'ae_raw'),
               smae_calibrated=macro(pred[pred.model==m],'ae_cal')) for m in MODELS]
    table=pd.DataFrame(rows).sort_values('smae_calibrated')
    table.to_csv(out/'comparison.csv',index=False)
    pred.to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame(configs).to_csv(out/'selected_configurations.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'calibration.csv',index=False)
    strata=pred.groupby(['model','fold','age_group','horizon'])[['ae_raw','ae_cal']].mean()
    strata.to_csv(out/'stratified_smae.csv')
    strata.groupby(['model','fold']).mean().to_csv(out/'season_smae.csv')
    strata.groupby(['model','horizon']).mean().to_csv(out/'horizon_smae.csv')
    ci=paired_bootstrap(pred);ci.to_csv(out/'paired_block_bootstrap.csv',index=False)
    keep.to_csv(out/'fixed_test_keys.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    ax.barh(table.model,table.smae_calibrated,color=['#2874B4' if m=='PP-Former' else '#969696' for m in table.model])
    ax.invert_yaxis();ax.set_xlabel('Calibrated macro sMAE (lower is better)')
    for i,v in enumerate(table.smae_calibrated):ax.text(v,i,f' {v:.4f}',va='center')
    ax.set_xlim(0,table.smae_calibrated.max()*1.18);fig.tight_layout()
    fig.savefig(out/'comparison.png',dpi=220);plt.close(fig)
    jobs=[json.loads(p.read_text()) for p in (ROOT/'jobs').glob('*/complete.json')]
    txt=['# 한국 대상 PP-Former 및 6개 공식 비교 모델 재학습 결과','',
         '이 결과는 이미 연구 개발에 사용한 한국 자료를 재분석한 후속 비교실험이다. 독립적인 신규 홀드아웃 검증 또는 실제 당시 발표 버전의 전향적 평가로 해석하지 않는다.','',
         f'완료 학습: {len(jobs)}회. 각 모델 8개 후보 × 4개 시즌에서 검증한 뒤 상위 2개 후보를 각각 5개 시드로 반복했다. 검증셋에서 단일 설정의 5개 시드 평균 또는 두 설정의 10개 모델 평균을 선택하고, 선택 잠금 뒤에 시험 예측을 산출했다.','',
         '| 모델 | 보정 전 sMAE | 보정 후 sMAE |','|---|---:|---:|']
    txt += [f'| {r.model} | {r.smae_raw:.4f} | {r.smae_calibrated:.4f} |' for r in table.itertuples()]
    txt += ['', '모든 모델을 동일한 4,690개 시험 예측에서 비교했으며, 시즌·연령군·호라이즌에 동일 가중치를 부여했다. 보정 계수는 각 폴드·호라이즌의 보정 시즌에서만 0.80–1.40(0.02 간격)으로 선택했다.', '',
        'PP-Former 대비 차이는 `paired_block_bootstrap.csv`에 저장했다. 양수는 PP-Former의 오차가 더 낮음을 뜻한다. 4주·8주 블록의 점별 95% 구간이며 다중비교 보정이나 새로운 시즌에 대한 일반화 보장이 아니다. 시드·하이퍼파라미터 선택의 불확실성은 해당 구간에 포함하지 않았다.', '',
        '한국 입력: 16주·15개 피처, ILI/검출률 계열 1주 지연, 7개 연령군, 1–4주 앞 예측. F5(2025–26)는 원고 데이터와 동일한 첫 20주이며 완결 시즌이 아니다. 기존 F2 분할은 2021년 일부 학습 자료가 2019년 검증 시즌보다 뒤에 있으므로 모든 분할을 엄격한 시간순 train→val→cal→test라고 표현하지 않는다.', '',
        '해외 사전학습은 각 폴드의 가장 이른 시험 예측 원점보다 1주 앞에서 절단했다. 사전학습 내부에서는 계열별 85/15 시간 분할과 원자료 의존 구간 제거를 적용했다. 동일 국가의 여러 계열은 독립 국가가 아니며, 이 분할은 출처 계통 분리 검증이 아니다.', '',
        '공식 PatchTST는 채널 독립 원형이다. 다른 공식 모델도 저자 코드를 그대로 사용하고 입력 길이·커널 등 과제 설정만 조정했다. 모든 비교 모델은 ILI 출력 채널만 지도학습했으며 미래 정답 또는 미래 관측 공변량을 디코더에 넣지 않았다. 세부 설정과 한계는 `../PROTOCOL_KO.md`에 있다.', '',
        '![모델 비교](comparison.png)','',
        '재현: `../manifest.json`, `../official_repositories.json`, `../selection_locked.json`, `../jobs/*/model.pt`, `../jobs/*/pretrained.pt`.']
    (out/'REPORT_KO.md').write_text('\n'.join(txt)+'\n')
    print(table.to_string(index=False))


if __name__=='__main__':summarize()
