"""Recalibrate alarms on the locked final PP ensemble without training."""
import sys
from common import *
sys.path.insert(0,str(SOURCE/'source'))
import train as T
import dataset as D
D.PANEL=SOURCE/'inputs/kr_weekly_panel.csv'
OUT=HERE/'l4'
MODES=['local','pooled_exclude_test','pooled']
LABELS=['폴드별','통합(평가 시즌 제외)','통합']

def metrics(d,m):
    event=d.y_true.to_numpy()>=d.q75.to_numpy()
    alarm=d.y_pred.to_numpy()>=m*d.q75.to_numpy()
    tp=int((event&alarm).sum());fp=int((~event&alarm).sum())
    fn=int((event&~alarm).sum());tn=int((~event&~alarm).sum())
    assert tp+fn>0 and fp+tn>0
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,recall=tp/(tp+fn),fpr=fp/(fp+tn),n=len(d))

def fit(d):
    lo,hi=.2,5.
    for _ in range(40):
        mid=(lo+hi)/2
        if metrics(d,mid)['fpr']>.15:lo=mid
        else:hi=mid
    return (lo+hi)/2

def main():
    OUT.mkdir(exist_ok=True)
    allpred=final_predictions();allpred.to_csv(HERE/'baseline_predictions.csv',index=False)
    d=allpred[allpred.model.eq('PP-Former')].copy()
    folds=T.make_folds(nested=True);q={};fm={f.fold_id:f for f in folds}
    for f in folds:
        for age in T.AGE_GROUPS:
            fd=T.FoldData(f,age,seq_len=16,lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            q[f.fold_id,age]=fd.alarm_threshold
    d['q75']=[q[f,a] for f,a in zip(d.fold,d.age_group)]
    cal=d[d.split.eq('cal')].copy();test=d[d.split.eq('test')].copy()
    assert len(test)==4690
    cal['cal_season']=cal.fold.map({f.fold_id:f.cal_season for f in folds})
    audit=[];rows=[];decisions=[]
    for f in folds:
        for mode in MODES:
            c=cal[cal.fold.eq(f.fold_id)] if mode=='local' else cal[cal.cal_season.ne(f.test_season)] if mode=='pooled_exclude_test' else cal
            mult=fit(c);cm=metrics(c,mult)
            audit.append(dict(fold=f.fold_id,mode=mode,multiplier=mult,n_cal=len(c),cal_fpr=cm['fpr'],target_fpr=.15,
                donor_folds='|'.join(sorted(c.fold.unique())),donor_seasons='|'.join(map(str,sorted(c.cal_season.unique()))),
                target_season_present=bool(c.cal_season.eq(f.test_season).any()),
                later_season_present=bool(c.cal_season.gt(f.test_season).any()),
                later_donor_model_present=any(fm[k].test_season>f.test_season for k in c.fold.unique())))
            g=test[test.fold.eq(f.fold_id)].copy()
            rows.append(dict(fold=f.fold_id,mode=mode,multiplier=mult,**metrics(g,mult)))
            g['mode']=mode;g['threshold']=mult*g.q75;g['event']=g.y_true>=g.q75;g['alarm']=g.y_pred>=g.threshold
            decisions.append(g)
    seasons=pd.DataFrame(rows);audit=pd.DataFrame(audit);points=pd.concat(decisions,ignore_index=True)
    assert not audit[audit['mode'].eq('pooled_exclude_test')].target_season_present.any()
    for r in seasons.itertuples():
        g=points[(points.fold==r.fold)&(points['mode']==r.mode)]
        counts=pd.crosstab(g.event,g.alarm).reindex(index=[False,True],columns=[False,True],fill_value=0)
        assert (int(counts.loc[True,True]),int(counts.loc[False,True]),int(counts.loc[True,False]),int(counts.loc[False,False]))==(r.tp,r.fp,r.fn,r.tn)
    for f in ['F4','F5']:
        a=seasons[(seasons.fold==f)&seasons['mode'].eq('pooled')].iloc[0]
        b=seasons[(seasons.fold==f)&seasons['mode'].eq('pooled_exclude_test')].iloc[0]
        np.testing.assert_array_equal(a[['multiplier','tp','fp','fn','tn']],b[['multiplier','tp','fp','fn','tn']])
    rows=[]
    for mode in MODES:
        g=seasons[seasons['mode'].eq(mode)]
        rows.append(dict(mode=mode,recall=g.recall.mean(),fpr=g.fpr.mean(),fpr_sd=g.fpr.std(ddof=1),
             fpr_min=g.fpr.min(),fpr_max=g.fpr.max(),recall_micro=g.tp.sum()/(g.tp.sum()+g.fn.sum()),
             fpr_micro=g.fp.sum()/(g.fp.sum()+g.tn.sum())))
    summary=pd.DataFrame(rows).set_index('mode')
    lines=['| 지표 | '+' | '.join(LABELS)+' |','|---|---:|---:|---:|']
    for label,col in [('재현율','recall'),('평균 FPR','fpr'),('FPR 표준편차','fpr_sd')]:
        lines.append('| '+label+' | '+' | '.join(f'{summary.loc[m,col]:.6f}' for m in MODES)+' |')
    lines.append('| FPR 범위 | '+' | '.join(f'{summary.loc[m,"fpr_min"]:.6f}–{summary.loc[m,"fpr_max"]:.6f}' for m in MODES)+' |')
    table='\n'.join(lines)
    (OUT/'RESULTS_KO.md').write_text('''# VIII절 최종 PP-Former의 L4 재산출

최종 앙상블의 같은 시험 예측을 고정하고 보정자료만 바꿨다. 보정 전 점예측 sMAE 기준값은 0.537905581409025이다. 세 조건의 재현율/FPR은 이 점예측을 이용하여 각각 보정한 경보 결과다.

'''+table+'''

이벤트는 폴드·연령별 학습 ILI q75 이상, 발령은 예측값≥m×q75이다. 기존 목표 FPR 0.15 이분법을 유지한다. FPR은 FP/(FP+TN), 표준편차는 네 시즌의 표본 SD이다. 이산 표본 때문에 보정 FPR≤0.15를 보장하지 않는다.

평가 시즌을 제외한 통합 조건도 이후 시즌과 이후 모델의 예측을 포함할 수 있다. 조건 간 차이는 자료량·구성·정보 노출이 함께 바뀐 기술적 비교이며 순수한 누출의 인과효과가 아니다. F4/F5에서는 제외·통합 조건이 동일하다.
''')
    summary.to_csv(OUT/'summary.csv')
    seasons.to_csv(OUT/'season_metrics.csv',index=False)
    audit.to_csv(OUT/'calibration_audit.csv',index=False)
    points.to_csv(OUT/'decisions.csv',index=False)
    inputs={str((SOURCE/'selection_locked.json').relative_to(ROOT)):sha(SOURCE/'selection_locked.json')}
    for s in js(SOURCE/'selection_locked.json')['selections']:
        if s['model'] not in MODELS:continue
        for m in s['members']:
            path=SOURCE/'jobs'/m/'predictions.csv';inputs[str(path.relative_to(ROOT))]=sha(path)
    dump(OUT/'input_manifest.json',inputs)
    dump(OUT/'checks.json',dict(passed=True,baseline_predictions_reproduced=True,confusion_counts_independently_verified=True,
        target_season_excluded=True,f4_f5_pooled_equal=True,new_training=False,new_inference=False,completed=now()))
    print(table)

if __name__=='__main__':main()
