"""Matched L1/L2 persistence scenarios across the entire frozen corpus."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CORPUS=ROOT/'rerun_1011/data/panel/pretrain_big.csv'
CONDITIONS=['reference','L1','L2','L1+L2']
WEEK=pd.Timedelta(days=7)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def nation(name):
    if name=='USA' or name.startswith('CDC|hhs'):return 'USA'
    return name.removeprefix('FluID|')

def valid_series(g):
    g=g.sort_values('date').copy()
    assert not g.date.duplicated().any()
    iso=g.date.dt.isocalendar()
    covid=((iso.year>2020)|((iso.year==2020)&(iso.week>=14)))&((iso.year<2022)|((iso.year==2022)&(iso.week<=22)))
    g['season']=(iso.year-(iso.week<36)).astype(int)
    g['ok']=np.isfinite(g.ili)&~covid
    return g,g.set_index('date').ili.where(g.set_index('date').ok)

def point(y,date,h):
    t=date-h*WEEK
    values=[y.get(t-WEEK,np.nan),y.get(t,np.nan),y.get(t+WEEK,np.nan),y.get(date,np.nan)]
    if not np.isfinite(values).all():return None
    prev,at,nxt,target=map(float,values)
    return dict(origin=t,y_true=target,y_previous=prev,y_origin=at,y_next=nxt,
                reference=prev,L1=(4*prev+3*at)/7,L2=at,**{'L1+L2':(4*at+3*nxt)/7})

def external():
    d=pd.read_csv(CORPUS,parse_dates=['date'])
    systems=sorted(d.country.unique())
    assert len(systems)==69 and len({nation(c) for c in systems})==59
    audit=[];attempts=[];allpoints=[]
    for system,g0 in d.groupby('country'):
        g,y=valid_series(g0)
        chosen=None
        # Selection depends only on dates and availability, never errors.
        for season in sorted(g.loc[g.ok,'season'].unique(),reverse=True):
            te=g[(g.season==season)&g.ok]
            tr=g[(g.season<season)&g.ok]
            sd=float(tr.ili.std(ddof=0)) if len(tr) else float('nan')
            reason=''
            if len(te)<25:reason='fewer_than_25_observed_test_weeks'
            elif len(tr)<52:reason='fewer_than_52_prior_observed_weeks'
            elif not np.isfinite(sd) or sd<=0:reason='nonpositive_training_sd'
            pts=[]
            if not reason:
                for date in te.date:
                    for h in [1,2,3,4]:
                        q=point(y,date,h)
                        if q is not None:
                            pts.append(dict(system=system,country=nation(system),season=int(season),
                                date=date,horizon=h,sd=sd,**q))
                counts={h:sum(q['horizon']==h for q in pts) for h in [1,2,3,4]}
                if min(counts.values())<10:reason='fewer_than_10_paired_targets_at_a_horizon'
            attempts.append(dict(system=system,country=nation(system),season=int(season),
                observed_test_weeks=len(te),prior_weeks=len(tr),status=reason or 'included'))
            if reason:continue
            chosen=dict(system=system,country=nation(system),status='included',season=int(season),
                train_start=tr.date.min(),train_end=tr.date.max(),test_start=te.date.min(),test_end=te.date.max(),
                training_weeks=len(tr),observed_test_weeks=len(te),sd=sd,
                paired_points=len(pts),available_target_horizon_points=4*len(te),
                coverage=len(pts)/(4*len(te)),**{f'n_h{h}':v for h,v in counts.items()})
            assert tr.date.max()<te.date.min()
            allpoints.extend(pts)
            break
        audit.append(chosen or dict(system=system,country=nation(system),status='no_eligible_season'))
    a=pd.DataFrame(audit);a.to_csv(HERE/'external_inventory.csv',index=False)
    pd.DataFrame(attempts).to_csv(HERE/'eligibility_attempts.csv',index=False)
    p=pd.DataFrame(allpoints)
    assert not p.duplicated(['system','date','horizon']).any()
    p.to_csv(HERE/'external_paired_points.csv',index=False)
    rows=[]
    for system,g in p.groupby('system'):
        for cond in CONDITIONS:
            err=(g[cond]-g.y_true).abs()/g.sd
            rows.append(dict(system=system,country=nation(system),condition=cond,
                             smae=err.groupby(g.horizon).mean().mean(),n=len(g),season=int(g.season.iloc[0])))
    s=pd.DataFrame(rows)
    s.to_csv(HERE/'external_system_scores.csv',index=False)
    countries=s.groupby(['country','condition'],as_index=False).agg(smae=('smae','mean'),n_systems=('system','nunique'))
    countries.to_csv(HERE/'external_country_scores.csv',index=False)
    summaries=[]
    for unit,df,col in [('country',countries,'country'),('system',s,'system')]:
        pivot=df.pivot(index=col,columns='condition',values='smae')
        for cond in CONDITIONS:
            base=float(pivot.reference.mean()); value=float(pivot[cond].mean())
            delta=pivot[cond]-pivot.reference
            summaries.append(dict(aggregation=unit,condition=cond,n_units=len(pivot),
                smae=value,baseline=base,delta=value-base,relative_reduction_pct=100*(base-value)/base,
                units_lower=int((delta < -1e-12).sum()),units_equal=int((delta.abs()<=1e-12).sum()),
                units_higher=int((delta>1e-12).sum()),n_paired_points=len(p)))
    sm=pd.DataFrame(summaries);sm.to_csv(HERE/'external_summary.csv',index=False)
    print('External coverage:',s.system.nunique(),'systems;',countries.country.nunique(),'countries/regions;',len(p),'paired points')
    print(sm.to_string(index=False))
    return dict(included_systems=s.system.nunique(),included_countries=countries.country.nunique(),points=len(p),
                excluded=a[a.status!='included'].to_dict('records'))

def korea():
    reference=pd.read_csv(ROOT/'l3_selection_20261202/models/Persistence/test_predictions.csv')
    reference=reference[reference['mode']=='local'].copy()
    reference.date=pd.to_datetime(reference.date)
    assert len(reference)==4690
    panel=pd.read_csv(ROOT/'rerun_1011/data/panel/kr_weekly_panel.csv',parse_dates=['date'])
    series={a:valid_series(g)[1] for a,g in panel.groupby('age_group')}
    pts=[]
    for r in reference.itertuples():
        q=point(series[r.age_group],r.date,int(r.horizon))
        assert q is not None,(r.fold,r.age_group,r.date,r.horizon)
        assert abs(q['y_true']-r.y_true)<1e-10
        assert abs(q['reference']-r.y_pred)<1e-10
        pts.append(dict(fold=r.fold,age_group=r.age_group,horizon=int(r.horizon),date=r.date,sd=r.sd,**q))
    p=pd.DataFrame(pts);p.to_csv(HERE/'korea_paired_points.csv',index=False)
    rows=[]
    for cond in CONDITIONS:
        e=p.assign(ae=(p[cond]-p.y_true).abs()/p.sd)
        season=e.groupby(['fold','age_group','horizon']).ae.mean().groupby('fold').mean()
        rows.append(dict(condition=cond,smae=season.mean(),n_points=len(e),**{f'smae_{f}':v for f,v in season.items()}))
    out=pd.DataFrame(rows);base=out.iloc[0].smae
    out['relative_reduction_pct']=100*(base-out.smae)/base
    expected=[0.6416498610199136,0.5730307274718807,0.5096909945655865,0.4238315500817862]
    np.testing.assert_allclose(out.smae,expected,rtol=0,atol=1e-12)
    out.to_csv(HERE/'korea_summary.csv',index=False)
    print('Korea original numbers reproduced:');print(out.to_string(index=False))

if __name__=='__main__':
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [CORPUS,ROOT/'rerun_1011/data/panel/kr_weekly_panel.csv',
        ROOT/'korea_six_models_20261123/summary/fixed_test_keys.csv',HERE/'PROTOCOL_KO.md',Path(__file__)]}
    (HERE/'persistence_input_manifest.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False)+'\n')
    result=external();korea()
    (HERE/'persistence_checks.json').write_text(json.dumps(dict(passed=True,**result,korea_original_reproduced=True),indent=2)+'\n')
