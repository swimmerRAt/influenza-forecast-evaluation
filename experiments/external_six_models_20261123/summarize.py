"""Locked, common-cohort comparison, with countries weighted equally."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from plan import MODELS,FOLDS

ROOT=Path(__file__).resolve().parent
KEY=['fold','split','age_group','horizon','date']
GRID=np.round(np.arange(.8,1.401,.02),2)


def country_score(d,col):
    return float(d.groupby(['season','age_group','horizon'])[col].mean().groupby('season').mean().mean())


def ensemble(members,root=ROOT):
    ds=[]
    for member in members:
        folder=root/'jobs'/member
        assert (folder/'evaluation_complete.json').exists(),member
        d=pd.read_csv(folder/'predictions.csv')
        assert not d.duplicated(KEY).any()
        if ds:
            names=KEY+['season','origin','y_true','sd','high_threshold']
            pd.testing.assert_frame_equal(ds[0][names].sort_values(KEY).reset_index(drop=True),
                                          d[names].sort_values(KEY).reset_index(drop=True))
        ds.append(d)
    raw=pd.concat(ds,ignore_index=True)
    assert (raw.groupby(KEY).size()==len(members)).all()
    return raw.groupby(KEY,as_index=False).agg(season=('season','first'),origin=('origin','first'),
        y_true=('y_true','first'),sd=('sd','first'),high_threshold=('high_threshold','first'),y_pred=('y_pred','mean'))


def calibrate(e):
    scales={}
    for h,g in e[e.split=='cal'].groupby('horizon'):
        scores=[((k*g.y_pred-g.y_true).abs()/g.sd).groupby(g.age_group).mean().mean() for k in GRID]
        scales[h]=float(GRID[int(np.argmin(scores))])
    assert set(scales)=={1,2,3,4}
    test=e[e.split=='test'].copy()
    test['pred_cal']=test.y_pred*test.horizon.map(scales)
    for suffix,p in [('raw','y_pred'),('cal','pred_cal')]:
        test[f'abs_{suffix}']=(test[p]-test.y_true).abs()
        test[f'sq_{suffix}']=(test[p]-test.y_true).pow(2)
        test[f'ae_{suffix}']=test[f'abs_{suffix}']/test.sd
    return test,scales


def tables(pred):
    rows=[]
    for (country,model),g in pred.groupby(['fold','model']):
        rows.append(dict(country=country,model=model,n=len(g),
            smae_raw=country_score(g,'ae_raw'),smae_calibrated=country_score(g,'ae_cal'),
            mae_raw=country_score(g,'abs_raw'),mae_calibrated=country_score(g,'abs_cal'),
            rmse_raw=np.sqrt(country_score(g,'sq_raw')),rmse_calibrated=np.sqrt(country_score(g,'sq_cal'))))
    countries=pd.DataFrame(rows)
    assert countries.groupby('model').country.nunique().eq(len(FOLDS)).all()
    macro=countries.groupby('model',as_index=False)[['smae_raw','smae_calibrated']].mean().sort_values('smae_calibrated')
    return countries,macro


def paired_bootstrap(pred,reps=2000):
    rows=[]
    for country in FOLDS:
        g=pred[pred.fold==country]
        seasons=sorted(g.season.unique())
        for block in [4,8]:
            rng=np.random.default_rng(11323+block)
            draws={m:np.zeros(reps) for m in MODELS if m!='PP-Former'}
            for season in seasons:
                p=g[g.season==season].pivot(index='date',columns=['model','age_group','horizon'],values='ae_cal')
                n=len(p);ix=((rng.integers(0,n,size=(reps,int(np.ceil(n/block))))[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
                ref=p['PP-Former'].to_numpy()
                assert np.isfinite(ref).all()
                for m in draws:
                    delta=p[m].to_numpy()-ref
                    assert np.isfinite(delta).all()
                    draws[m]+=delta[ix].mean(axis=(1,2))/len(seasons)
            for m,d in draws.items():
                rows.append(dict(country=country,comparator=m,block_weeks=block,
                    delta_smae_comparator_minus_pp=country_score(g[g.model==m],'ae_cal')-country_score(g[g.model=='PP-Former'],'ae_cal'),
                    lower95=float(np.quantile(d,.025)),upper95=float(np.quantile(d,.975)),replicates=reps))
    return pd.DataFrame(rows)


def summarize(root=ROOT,reps=2000):
    root=Path(root);out=root/'summary';out.mkdir(exist_ok=True)
    lock=json.loads((root/'selection_locked.json').read_text())
    parts=[];calibration=[];matched=[]
    val_options=pd.read_csv(root/'validation_ensemble_selection.csv')
    shortlist=json.loads((root/'shortlist.json').read_text())['jobs']
    for s in lock['selections']:
        e=ensemble(s['members'],root)
        expected=pd.read_csv(root/'inputs'/s['fold']/'fixed_keys.csv')
        pd.testing.assert_frame_equal(e[KEY].sort_values(KEY).reset_index(drop=True),expected[KEY].sort_values(KEY).reset_index(drop=True))
        test,scales=calibrate(e);test['model']=s['model'];test['members']=len(s['members']);parts.append(test)
        calibration.extend(dict(model=s['model'],country=s['fold'],horizon=h,k=k) for h,k in scales.items())
        # Equal-size five-seed sensitivity, chosen using validation alone.
        options=val_options[(val_options.model==s['model'])&(val_options.fold==s['fold'])&val_options.option.ne('equal_top2')]
        best=options.sort_values(['val_smae','option']).iloc[0].option
        members=[j['id'] for j in shortlist if j['model']==s['model'] and j['fold']==s['fold'] and j['spec']['candidate']==best]
        assert len(members)==5
        t,_=calibrate(ensemble(members,root));t['model']=s['model'];matched.append(t)
    pred=pd.concat(parts,ignore_index=True)
    assert not pred.duplicated(['model']+KEY).any()
    assert pred.groupby(KEY)[['y_true','sd','season']].nunique().eq(1).all().all()
    countries,macro=tables(pred)
    countries.to_csv(out/'country_comparison.csv',index=False);macro.to_csv(out/'five_country_macro.csv',index=False)
    pred.to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'calibration.csv',index=False)
    pred.groupby(['fold','model','season','age_group','horizon'])[['ae_raw','ae_cal','abs_raw','abs_cal','sq_raw','sq_cal']].mean().to_csv(out/'stratified_errors.csv')
    matched_c,matched_m=tables(pd.concat(matched,ignore_index=True))
    matched_c.to_csv(out/'matched_five_seed_countries.csv',index=False);matched_m.to_csv(out/'matched_five_seed_macro.csv',index=False)
    loo=[]
    for omitted in FOLDS:
        t=countries[countries.country!=omitted].groupby('model',as_index=False)[['smae_raw','smae_calibrated']].mean()
        t['excluded_country']=omitted;loo.append(t)
    pd.concat(loo).to_csv(out/'leave_one_country_out.csv',index=False)
    paired_bootstrap(pred,reps).to_csv(out/'paired_block_bootstrap.csv',index=False)
    jobs=[json.loads(p.read_text()) for p in (root/'jobs').glob('*/complete.json')]
    pd.DataFrame([dict(id=j['job']['id'],country=j['job']['fold'],model=j['job']['model'],seconds=j['seconds'],
                      parameters=j['parameters'],peak_memory_mib=j['peak_memory_mib']) for j in jobs]).to_csv(out/'resources.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,code in zip(axes.flat,FOLDS+['Macro']):
        t=macro if code=='Macro' else countries[countries.country==code].sort_values('smae_calibrated')
        ax.barh(t.model,t.smae_calibrated,color=['#246EB9' if m=='PP-Former' else '#929DAA' for m in t.model])
        ax.invert_yaxis();ax.set_title(code);ax.set_xlabel('Calibrated sMAE (lower is better)')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'comparison.{ext}',dpi=220)
    plt.close(fig)
    wide=countries.pivot(index='model',columns='country',values='smae_calibrated').reindex(MODELS)
    lines=['# 해외 5개국 대상 PP-Former 및 6개 공식 비교 모델 결과','',
        '대만(TW), 스위스(CH), 잉글랜드(UK), 프랑스(FR), 포르투갈 본토(PT). 각 국가를 개별 타깃으로 새로 학습했다. 한국 모델의 zero-shot 평가가 아니다.','',
        f'총 {len(jobs)}회 학습. 모델·국가별 8개 설정을 검증하고 상위 2개를 5개 시드로 반복한 뒤 검증 오차로 5멤버 또는 10멤버 앙상블을 선택했다. 선택 잠금 이후에만 시험 예측을 생성했다.','',
        '| 모델 | TW | CH | UK | FR | PT | 5개국 평균 |','|---|---:|---:|---:|---:|---:|---:|']
    for m in MODELS:
        values=[wide.loc[m,c] for c in FOLDS]+[float(macro.set_index('model').loc[m,'smae_calibrated'])]
        lines.append('| '+m+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['',
        '주 지표는 보정 후 sMAE다. 국가 안에서 시험 시즌·연령군·1–4주 호라이즌에 동일 가중치를 주고, 국가 간에는 각각 1/5를 부여했다. `country_comparison.csv`에 보정 전후 sMAE 및 국가 원단위 MAE/RMSE를 모두 저장했다. RMSE는 동일 층 가중 MSE의 제곱근이다. 원단위 오차는 국가 간 합산하지 않았다.','',
        '보정은 각 국가의 2023/24 보정 시즌만 사용했다. 2024/25 및 2025/26 시험 시즌 동안 재학습·재선택·재보정하지 않았다. 모델별 표본은 각국의 기존 고정 시험 키와 정확히 같다.','',
        '모든 모델에 16주 입력, 공통 ILI/달력 8피처, ILI 계열 1주 지연을 적용했다. 공식 PatchTST는 채널 독립 원형이다. PP-Former는 원래 잔차 앵커·연령 임베딩을 사용하며, 비교군은 공식 수준 출력과 내부 정규화를 유지했다. 사전학습 후보에는 동일한 대상국 제외 코퍼스를 제공했다.','',
        '두 사전학습 코퍼스에서 5개 대상국과 호주를 제외하고 2022-01-03 이전 관측만 사용했다. 계열별 시간 분할과 원자료 의존 구간 제거를 적용했다. 보정/시험값 교란 시 학습·검증·사전학습 배열 및 스케일러 불변성을 확인했다.','',
        '4주·8주 블록의 국가별 점별 95% 구간은 `paired_block_bootstrap.csv`에 있다. 차이는 비교군−PP-Former이므로 양수가 PP-Former의 작은 오차를 뜻한다. 다중비교 보정은 없고, 모델 선택의 불확실성을 포함하지 않는다. 5개국 평균은 기술 통계다.','',
        '`matched_five_seed_macro.csv`는 모델마다 검증에서 고른 단일 설정의 5시드 평균만 사용하는 동일 앙상블 크기 민감도다. `leave_one_country_out.csv`에 모든 국가의 제외 평균을 저장했다.','',
        '한계: 기존에 결과를 확인한 자료에서의 후속 개발 평가다. 5개국 집합은 과거 호주 결과 확인 후 선정됐으며 신규 독립 확증 평가가 아니다. 프랑스는 2020년 감시 방식 변경, 포르투갈은 진료 코드·포착률 변화 가능성, 잉글랜드는 발표본 간 차이가 남는다. 이번 실행은 기존 주간 발표본 우선 스냅샷을 고정했으며 UK_annual 재학습은 포함하지 않는다. 모든 자료는 사후 확보 버전이다. 한국 실험은 15피처·다른 폴드이므로 한국과 해외 오차를 한 평균으로 합치지 않는다.','',
        '![국가별 비교](comparison.png)','',
        '재현 자료: `../manifest.json`, `../selection_locked.json`, `../verification_report.json`, `verification.json`, `../jobs/*/model.pt`.']
    (out/'REPORT_KO.md').write_text('\n'.join(lines)+'\n')
    print(macro.to_string(index=False))


if __name__=='__main__':summarize()
