"""Origin-available epidemic phases and paired conditional uncertainty."""
import argparse
import sys
from common import *
sys.path.insert(0,str(SOURCE/'source'))
from splits import make_folds
OUT=HERE/'summary'
W=pd.Timedelta(weeks=1)
PHASES=['rising','stable','falling']

def context():
    base=pd.read_csv(HERE/'baseline_predictions.csv',parse_dates=['date','origin'])
    base=base[base.model.eq('PP-Former')&base.split.eq('test')]
    panel=pd.read_csv(SOURCE/'inputs/kr_weekly_panel.csv',parse_dates=['date'])
    rows=[];thresholds=[]
    for f in make_folds(nested=True):
        for age,g in panel.groupby('age_group'):
            g=g.set_index('date').sort_index();train=g.valid&g.season.isin(f.train_seasons)
            sd=float(g.loc[train,'ili'].std(ddof=0))+1e-8
            y=g.ili.where(g.observed&~g.covid_masked);td=set(g.index[train]);slopes=[]
            for end in sorted(td):
                dates=[end-2*W,end-W,end]
                if all(d in td for d in dates):
                    values=y.reindex(dates).to_numpy(float)
                    if np.isfinite(values).all():slopes.append(abs((values[2]-values[0])/(2*sd)))
            taus={q:float(np.quantile(slopes,q)) for q in [.33,.5,.67]}
            thresholds.extend(dict(fold=f.fold_id,age_group=age,q=q,tau=t,sd=sd,n_train_slopes=len(slopes)) for q,t in taus.items())
            for r in base[(base.fold==f.fold_id)&(base.age_group==age)].itertuples():
                values=y.reindex([r.origin-3*W,r.origin-2*W,r.origin-W]).to_numpy(float)
                assert np.isfinite(values).all();assert abs(sd-r.sd)<1e-10
                slope=(values[2]-values[0])/(2*sd)
                row=dict(fold=f.fold_id,split='test',age_group=age,horizon=r.horizon,date=r.date.strftime('%Y-%m-%d'),
                         origin=r.origin.strftime('%Y-%m-%d'),slope=slope,latest_available=(r.origin-W).strftime('%Y-%m-%d'))
                for q,tau in taus.items():row[f'phase_{q:.2f}']='rising' if slope>tau else 'falling' if slope< -tau else 'stable'
                rows.append(row)
    d=pd.DataFrame(rows);assert len(d)==4690 and not d.duplicated(KEY).any()
    d.to_csv(OUT/'phase_context.csv',index=False);pd.DataFrame(thresholds).to_csv(OUT/'phase_thresholds.csv',index=False)
    return d

def macro(d,column):
    return float(d.groupby(['fold','age_group','horizon'])[column].mean().groupby('fold').mean().mean())

def intervals(d,reps=2000):
    rows=[]
    for block in [4,8]:
        rng=np.random.default_rng(20261205+block)
        draws={ph:np.zeros(reps) for ph in ['all']+PHASES}
        valid={ph:np.ones(reps,bool) for ph in draws}
        adequate={ph:True for ph in draws}
        for fold,g in d.groupby('fold'):
            g=g.copy();g['origin']=pd.to_datetime(g.origin)
            calendar=pd.date_range(g.origin.min(),g.origin.max(),freq='7D');n=len(calendar)
            starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
            ix=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
            for ph in draws:
                subset=g if ph=='all' else g[g['phase_0.50'].eq(ph)]
                if subset.empty:
                    adequate[ph]=False;valid[ph][:]=False;continue
                adequate[ph] &= subset.origin.nunique()>=8
                pivot=subset.pivot(index='origin',columns=['age_group','horizon'],values='delta').reindex(calendar)
                array=pivot.to_numpy();sample=array[ix]
                count=np.isfinite(sample).sum(axis=1)
                values=np.divide(np.nansum(sample,axis=1),count,out=np.full(count.shape,np.nan),where=count>0)
                good=(count>0).all(axis=1)
                valid[ph]&=good
                draws[ph]+=np.where(good,values.mean(axis=1),0)/4
        for ph in draws:
            subset=d if ph=='all' else d[d['phase_0.50'].eq(ph)]
            ok=valid[ph];enough=adequate[ph] and ok.mean()>=.9
            vals=draws[ph][ok]
            rows.append(dict(phase=ph,block_weeks=block,delta=macro(subset,'delta'),valid_replicates=int(ok.sum()),
                sufficient=enough,lower95=float(np.quantile(vals,.025)) if enough else np.nan,
                upper95=float(np.quantile(vals,.975)) if enough else np.nan))
        ok=valid['rising']&valid['stable'];enough=adequate['rising'] and adequate['stable'] and ok.mean()>=.9
        vals=(draws['rising']-draws['stable'])[ok]
        observed=macro(d[d['phase_0.50'].eq('rising')],'delta')-macro(d[d['phase_0.50'].eq('stable')],'delta')
        rows.append(dict(phase='rising_minus_stable',block_weeks=block,delta=observed,valid_replicates=int(ok.sum()),
             sufficient=enough,lower95=float(np.quantile(vals,.025)) if enough else np.nan,
             upper95=float(np.quantile(vals,.975)) if enough else np.nan))
    return pd.DataFrame(rows)

def finish():
    ctx=pd.read_csv(OUT/'phase_context.csv')
    allpred=pd.read_csv(OUT/'ablation_predictions.csv');allpred=allpred[allpred.split.eq('test')]
    base=allpred[allpred.variant.eq('full')][KEY+['y_true','y_pred','sd']].rename(columns={'y_pred':'full_pred'})
    rows=[];pairs=[];cis=[];cal_rows=[];cal_cis=[]
    calibration=pd.read_csv(OUT/'ablation_calibration.csv')
    full_k=calibration[calibration.variant.eq('full')][['fold','horizon','multiplier']].rename(columns={'multiplier':'full_k'})
    for arm in VARIANTS:
        d=allpred[allpred.variant.eq(arm)][KEY+['y_pred']].merge(base,on=KEY,validate='one_to_one').merge(ctx,on=KEY,validate='one_to_one')
        d['full_error']=(d.full_pred-d.y_true).abs()/d.sd;d['variant_error']=(d.y_pred-d.y_true).abs()/d.sd
        d['delta']=d.variant_error-d.full_error;d['variant']=arm;pairs.append(d)
        for q in [.33,.5,.67]:
            for ph in ['all']+PHASES:
                sub=d if ph=='all' else d[d[f'phase_{q:.2f}'].eq(ph)]
                rows.append(dict(variant=arm,q=q,phase=ph,n=len(sub),cells=sub.groupby(['fold','age_group','horizon']).ngroups,
                    full_smae=macro(sub,'full_error'),variant_smae=macro(sub,'variant_error'),delta=macro(sub,'delta')))
        ci=intervals(d);ci['variant']=arm;cis.append(ci)
        if arm=='nopeak':
            arm_k=calibration[calibration.variant.eq(arm)][['fold','horizon','multiplier']].rename(columns={'multiplier':'arm_k'})
            cd=d.merge(full_k,on=['fold','horizon'],validate='many_to_one').merge(arm_k,on=['fold','horizon'],validate='many_to_one')
            for stage in ['own_cal','shared_full_cal']:
                cd['full_error']=(cd.full_pred*cd.full_k-cd.y_true).abs()/cd.sd
                scale=cd.arm_k if stage=='own_cal' else cd.full_k
                cd['variant_error']=(cd.y_pred*scale-cd.y_true).abs()/cd.sd
                cd['delta']=cd.variant_error-cd.full_error
                for ph in ['all']+PHASES:
                    sub=cd if ph=='all' else cd[cd['phase_0.50'].eq(ph)]
                    cal_rows.append(dict(stage=stage,variant=arm,phase=ph,n=len(sub),full_smae=macro(sub,'full_error'),
                        variant_smae=macro(sub,'variant_error'),delta=macro(sub,'delta')))
                cci=intervals(cd);cci['stage']=stage;cci['variant']=arm;cal_cis.append(cci)
    summary=pd.DataFrame(rows);uncertainty=pd.concat(cis,ignore_index=True)
    summary.to_csv(OUT/'phase_scores.csv',index=False);uncertainty.to_csv(OUT/'paired_block_intervals.csv',index=False)
    pd.DataFrame(cal_rows).to_csv(OUT/'phase_calibrated_scores.csv',index=False)
    pd.concat(cal_cis,ignore_index=True).to_csv(OUT/'phase_calibrated_intervals.csv',index=False)
    pd.concat(pairs).to_csv(OUT/'phase_paired_points.csv',index=False)
    nopeak=summary[(summary.variant=='nopeak')&summary.q.eq(.5)].set_index('phase')
    interaction=nopeak.loc['rising','delta']-nopeak.loc['stable','delta']
    lines=['| 유행 단계 | 전체 모델 sMAE | 정점 경로 제거 sMAE | 제거−전체 |','|---|---:|---:|---:|']
    for ph in PHASES:
        label={'rising':'상승기','stable':'안정기','falling':'하강기'}[ph]
        r=nopeak.loc[ph];lines.append(f'| {label} | {r.full_smae:.6f} | {r.variant_smae:.6f} | {r.delta:+.6f} |')
    cal_text=['| 분석 척도 | 상승기−안정기 오차 감소 차이 |','|---|---:|',f'| 보정 전(주 결과) | {interaction:+.6f} |']
    for stage,label in [('own_cal','모델별 보정'),('shared_full_cal','전체 모델의 보정배율 공통 적용')]:
        g=pd.DataFrame(cal_rows).query('stage == @stage').set_index('phase')
        cal_text.append(f'| {label} | {g.loc["rising","delta"]-g.loc["stable","delta"]:+.6f} |')
    (OUT/'PHASE_KO.md').write_text('''# 최종 모델 절차의 유행 단계 분석

보정 전 점예측을 사용한다. 단계는 원점에서 이용 가능한 t−1 및 t−3 ILI와 학습자료에서 정한 기울기 기준으로 정의한다. 양의 차이는 정점 경로를 포함한 전체 모델의 오차가 더 낮다는 뜻이다.

'''+ '\n'.join(lines)+f'\n\n상승기−안정기 오차 감소 차이: **{interaction:+.6f} sMAE**. 기존 0.0202는 이번 분석에 사용하지 않는다.\n\n'+ '\n'.join(cal_text)+'''

기존 보정 기반 단계 분석과의 구분을 위해 모델별 보정 및 전체 모델의 보정배율을 공통 적용한 보조 결과도 별도 산출했다. 주 결과는 VIII절의 보정 전 비교와 일치시킨다.
4주·8주 원점 블록 2,000회 조건부 구간은 paired_block_intervals.csv에 있다. 같은 원점의 연령·예측기간·두 모델을 함께 재표집했다. 원래 기여 셀이 비는 반복은 제외하며, 유효 반복 90% 미만 또는 기여 시즌의 단계별 원점 수가 8 미만이면 구간을 보고하지 않는다. 학습모델·관측된 네 시즌에 조건부인 구간이고 새로운 시즌·학습 재실행의 불확실성을 포함하지 않는다. 여러 구성요소 비교의 점별 구간이므로 다중비교를 통제한 확증으로 표현하지 않는다.
''')
    dump(OUT/'phase_checks.json',dict(passed=True,n_keys=4690,phase_uses_preorigin_observations=True,
        thresholds_train_only=True,baseline_raw=True,bootstrap_replicates=2000,completed=now(),code_sha256=sha(Path(__file__))))
    print('Phase interaction:',interaction)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--context-only',action='store_true');a=p.parse_args()
    OUT.mkdir(exist_ok=True);context()
    if not a.context_only:finish()
