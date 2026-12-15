"""Pointwise matched summaries. Read test outputs only after selection locks."""
from common import *
import argparse

OUT=HERE/'summary'
NAMES={'full':'전체 구성요소 적용','noanchor':'기준값 앵커링 제거',
       'nopeak':'정점 경로 제거(어텐션 계수 유지)','singlescale':'단일척도 임베딩',
       'nopretrain':'사전학습 단계 제거','random':'무작위 2개','level':'ILI 수준 상위 2개'}

def baseline():
    d=pd.read_csv(HERE/'baseline_predictions.csv');verify_baseline(d);return d

def load_arm(arm, selections=None):
    root=HERE/'arms'/arm
    lock=js(root/'selection_locked.json')
    assert lock['test_scoring_before_lock'] is False
    out=[]
    for s in selections or lock['selections']:
        paths=[]
        for member in s['members']:
            p=root/'jobs'/member
            assert sha(p/'predictions.csv')==js(p/'evaluation_complete.json')['sha256']
            paths.append(p/'predictions.csv')
        d=ensemble(paths);d['model']=s['model'];d['members']=len(paths);d['arm']=arm
        out.append(d)
    result=pd.concat(out,ignore_index=True)
    original=baseline()
    for model,g in result.groupby('model'):
        r=original[original.model.eq(model)]
        a=g.sort_values(KEY).reset_index(drop=True);b=r.sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(a[KEY],b[KEY])
        np.testing.assert_allclose(a[['y_true','sd']],b[['y_true','sd']],atol=1e-10,rtol=0)
    return result

def l2_report():
    d=load_arm('l2_p0');base=baseline();rows=[]
    for model in MODELS:
        a=score(base[(base.model==model)&base.split.eq('test')]);b=score(d[(d.model==model)&d.split.eq('test')])
        rows.append(dict(model=model,no_lag=b,lag1=a,lag1_minus_no_lag=a-b,
                         no_lag_error_reduction_pct=100*(a-b)/a))
    table=pd.DataFrame(rows);table.to_csv(OUT/'l2_table.csv',index=False)
    d.to_csv(OUT/'l2_predictions.csv',index=False)
    lines=['| 모델 | 지연 미반영 | 1주 지연 반영 | 증가량(반영−미반영) |','|---|---:|---:|---:|']
    lines += [f'| {r.model} | {r.no_lag:.5f} | {r.lag1:.5f} | {r.lag1_minus_no_lag:+.5f} |' for r in table.itertuples()]
    changes=[]
    for r in table.itertuples():
        direction='증가' if r.lag1_minus_no_lag>=0 else '감소'
        changes.append(f'{r.model}의 sMAE는 지연 반영에 따라 {abs(r.lag1_minus_no_lag):.5f} {direction}하였다')
    interpretation='. '.join(changes)+'. 관측한 고정 설정의 평균 차이이며, 통계적 유의성이나 모든 설정에 대한 견고성을 뜻하지 않는다.'
    (OUT/'L2_KO.md').write_text('''# 표 IV. 최종 모델 설정에서의 발표 지연 대조

PP-Former·공식 PatchTST의 VIII절 최종 설정·시드·앙상블 가중치를 고정하고 지연 미반영 조건으로 새로 학습하였다. 1주 지연 조건은 VIII절의 최종 예측을 재사용하였다. 한국 및 외부 입력창의 포함 기준과 시험 정답·분모는 고정했다. 입력 시프트와 그에 따른 학습 입력의 정규화 통계는 조건별로 산출했다. 지연 미반영 조건의 최적 설정을 새로 탐색한 결과가 아니다.

'''+ '\n'.join(lines)+'\n\n'+interpretation+'\n')
    return table

def l3_report():
    root=HERE/'arms/l3_pooled'
    validation=pd.read_csv(HERE/'l3_ensemble_validation.csv')
    locked=js(root/'selection_locked.json')
    single=[]
    for model in MODELS:
        vals=validation[(validation.model==model)&validation.option.ne('equal_top2')].groupby('option').val_smae.mean()
        chosen=min(vals.index,key=lambda c:(vals[c],c))
        tasks=js(root/'shortlist.json')['tasks']
        for f in FOLDS:
            ids=[t['job']['id'] for t in tasks if t['job']['model']==model and t['job']['fold']==f and t['job']['spec']['candidate']==chosen]
            assert len(ids)==5
            single.append(dict(model=model,fold=f,choice=chosen,members=ids))
    # Lock the requested single-configuration control before reading test values.
    single_lock=root/'single_configuration_locked.json'
    if single_lock.exists():
        assert js(single_lock)['selections']==single, 'Previously locked single configuration changed'
    else:
        dump(single_lock,dict(created=now(),selections=single,selection_uses_validation_only=True))
    data=load_arm('l3_pooled');single_data=load_arm('l3_pooled',single);base=baseline();rows=[]
    for model in MODELS:
        a=score(base[(base.model==model)&base.split.eq('test')])
        b=score(data[(data.model==model)&data.split.eq('test')])
        c=score(single_data[(single_data.model==model)&single_data.split.eq('test')])
        recipe=next(s['choice'] for s in locked['selections'] if s['model']==model)
        rows.append(dict(model=model,local=a,pooled=c,delta=c-a,pooled_single5=c,single5_delta=c-a,pooled_ensemble=b,ensemble_delta=b-a,pooled_recipe=recipe))
    prior=pd.read_csv(ROOT/'l3_selection_20261202/comparison.csv').set_index('model')
    for model in ['Ridge-AT','GBM-AT']:
        r=prior.loc[model];rows.append(dict(model=model,local=r.local_smae,pooled=r.pooled_smae,
            delta=r.pooled_smae-r.local_smae,pooled_single5=np.nan,single5_delta=np.nan,pooled_recipe='existing_local_pooled'))
    table=pd.DataFrame(rows).set_index('model').loc[['PP-Former','Ridge-AT','GBM-AT','PatchTST']].reset_index()
    table.to_csv(OUT/'l3_table.csv',index=False);single_data.to_csv(OUT/'l3_predictions.csv',index=False)
    data.to_csv(OUT/'l3_ensemble_predictions.csv',index=False)
    single_data.to_csv(OUT/'l3_single5_predictions.csv',index=False)
    lines=['| 모델 | 폴드별 최종 조건 | 통합 단일 설정(5시드) | 변화량 |','|---|---:|---:|---:|']
    lines += [f'| {r.model} | {r.local:.5f} | {r.pooled:.5f} | {r.delta:+.5f} |' for r in table.itertuples()]
    alt=['| 모델 | 통합 앙상블(5/10구성원, 보조) | 폴드별 최종 대비 변화량 |','|---|---:|---:|']
    alt += [f'| {r.model} | {r.pooled_ensemble:.5f} | {r.ensemble_delta:+.5f} |' for r in table.itertuples() if r.model in MODELS]
    by_model=table.set_index('model')
    local_gap=by_model.loc['Ridge-AT','local']-by_model.loc['PP-Former','local']
    pooled_gap=by_model.loc['Ridge-AT','pooled']-by_model.loc['PP-Former','pooled']
    gap_text=(f'Ridge-AT−PP-Former의 sMAE 차이는 폴드별 조건에서 {local_gap:+.5f}, '
              f'통합 조건에서 {pooled_gap:+.5f}였다. 양수는 PP-Former의 오차가 더 작음을 뜻한다.')
    (OUT/'L3_KO.md').write_text('''# 표 V. 최종 후보·앙상블 절차에 맞춘 모델 선택 대조

폴드별 조건은 VIII절 최종 모델이다. 주 표의 통합 조건은 요청한 공통 단일 설정이다. 동일한 8후보의 시드0 검증 sMAE를 네 폴드에 동일 가중하여 상위2개를 고른 뒤, 후보별 5시드 평균의 통합 검증 오차로 공통 설정 하나를 선택하여 모든 평가 시즌에 적용했다. 부족한 시드만 추가 학습했으며 선택에는 검증자료만 사용했다. 선택 내역은 single_configuration_locked.json에 보존한다.

'''+ '\n'.join(lines)+'\n\n'+gap_text+'''

5/10구성원 앙상블까지 허용한 공통 recipe 결과는 아래 보조 표에 보존한다. 주 표의 공통 단일 설정 대조는 폴드별 기준 조건과 앙상블 선택지도 달라진다. 두 분석 모두 기존 검증 기반 선택을 그대로 사용하며 시험 성능에 따라 선택을 바꾸지 않았다.

'''+ '\n'.join(alt)+'''

통합 선택은 평가 시즌의 간접적 포함, 검증자료량, 폴드별/전역 설정 제약을 함께 바꾼다. 따라서 모든 변화가 순수한 누출의 인과효과라고 주장하지 않는다. 기존 원 VIII절의 시간적 분할 한계도 유지된다.
''')
    return table

def calibrated(d):
    rows=[];parts=[];grid=np.round(np.arange(.8,1.401,.02),2)
    for fold,g in d.groupby('fold'):
        for h,c in g[g.split.eq('cal')].groupby('horizon'):
            values=[((k*c.y_pred-c.y_true).abs()/c.sd).groupby(c.age_group).mean().mean() for k in grid]
            k=float(grid[int(np.argmin(values))]);rows.append(dict(fold=fold,horizon=h,multiplier=k))
            t=g[g.split.eq('test')&g.horizon.eq(h)].copy();t['y_pred_raw']=t.y_pred;t['y_pred']=k*t.y_pred;parts.append(t)
    return pd.concat(parts,ignore_index=True),pd.DataFrame(rows)

def ablation_report():
    base=baseline();full=base[base.model.eq('PP-Former')].copy();full['variant']='full'
    parts=[full];rows=[];coeff=[]
    for arm in VARIANTS:
        d=load_arm(arm);d['variant']=arm;parts.append(d)
    allpred=pd.concat(parts,ignore_index=True)
    for arm,d in allpred.groupby('variant',sort=False):
        raw=score(d[d.split.eq('test')]);cal,k=calibrated(d);coeff.append(k.assign(variant=arm))
        rows.append(dict(variant=arm,smae_raw=raw,smae_calibrated=score(cal)))
    table=pd.DataFrame(rows).set_index('variant').loc[['full']+VARIANTS]
    table['delta_raw']=table.smae_raw-table.loc['full','smae_raw']
    table['relative_error_increase_pct']=100*table.delta_raw/table.loc['full','smae_raw']
    table.to_csv(OUT/'ablation_table.csv')
    allpred.to_csv(OUT/'ablation_predictions.csv',index=False)
    pd.concat(coeff).to_csv(OUT/'ablation_calibration.csv',index=False)
    a=['| 조건 | 보정 전 sMAE | 기준 대비 증가량 | 보정 후 sMAE(보조) |','|---|---:|---:|---:|']
    for arm in ['full','noanchor','nopeak','singlescale','nopretrain']:
        r=table.loc[arm];a.append(f'| {NAMES[arm]} | {r.smae_raw:.5f} | {r.delta_raw:+.5f} | {r.smae_calibrated:.5f} |')
    b=['| 토큰 선택 | 보정 전 sMAE | 기준 대비 증가량 | 보정 후 sMAE(보조) |','|---|---:|---:|---:|']
    for arm in ['full','random','level']:
        r=table.loc[arm];label='증가량 상위 2개' if arm=='full' else NAMES[arm]
        b.append(f'| {label} | {r.smae_raw:.5f} | {r.delta_raw:+.5f} | {r.smae_calibrated:.5f} |')
    (OUT/'ABLATIONS_KO.md').write_text('''# VIII.D 구성요소 및 선택 규칙 비교

기준은 VIII절의 최종 PP-Former이며 두 표에서 동일한 예측을 사용한다. 각 변형에도 동일한 8후보 탐색, 폴드별 상위2의 5시드 학습, 검증 기반 5/10구성원 앙상블 선택을 적용하였다. 따라서 동일 설정을 고정한 순수한 구조 개입이 아니라 동일 탐색 절차를 거친 변형 시스템의 성능 차이다. 두 표의 주 결과는 보정 전 sMAE이며 보정 후 점수는 별도 보조 분석이다.

'''+ '\n'.join(a)+'\n\n'+ '\n'.join(b)+'''

정점 경로 제거는 어텐션 계수 0.9를 유지한다. 사전학습 제거 조건에서도 공동 미세조정 후보는 외부 자료를 사용할 수 있다. 무작위 선택은 고정된 선택 seed에 조건부인 결과다. 유의성은 별도의 쌍체 구간을 확인한 뒤 판단한다. 기존 백분율·단계별 수치·토큰 비율은 이 결과로 자동 승계하지 않는다.
''')
    return allpred,table

def main():
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['l3','l2','ablation','all'],default='all');args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.part in ['l3','all']:print(l3_report().to_string(index=False))
    if args.part in ['l2','all']:print(l2_report().to_string(index=False))
    if args.part in ['ablation','all']:
        _,table=ablation_report();print(table.to_string())
    dump(OUT/'report_checks.json',dict(passed=True,part=args.part,baseline_reproduced=True,keys_targets_sd_matched=True,
         test_prediction_hashes_verified=True,completed=now(),report_code_sha256=sha(Path(__file__))))

if __name__=='__main__':main()
