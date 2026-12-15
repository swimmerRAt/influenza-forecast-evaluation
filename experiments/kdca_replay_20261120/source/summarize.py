"""Paired cell-macro scoring and origin-block uncertainty, no refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
ARMS=['A','B','C','D','C_same','D_same']
MODELS=['blocked','dlinear','gbm','persistence']
METRICS=['ae_raw','ae_cal','mae_raw','mae_cal','bias_raw','bias_cal']

def main():
    p=pd.read_csv(OUT/'predictions.csv')
    cells=p.groupby(['arm','model','age_group','horizon'])[METRICS].mean()
    cells.to_csv(OUT/'age_horizon_scores.csv')
    scores=cells.groupby(['arm','model']).mean()
    scores['rank']=scores.groupby('arm').ae_cal.rank(method='min')
    scores.to_csv(OUT/'scores.csv')
    cells.groupby(['arm','model','horizon']).mean().to_csv(OUT/'horizon_scores.csv')
    cells.groupby(['arm','model','age_group']).mean().to_csv(OUT/'age_scores.csv')
    weekly=p.groupby(['arm','model','origin']).ae_cal.mean()
    origins=sorted(p.origin.unique());n=len(origins)
    assert n==24
    arrays={(a,m):weekly.loc[(a,m)].reindex(origins).to_numpy() for a in ARMS for m in MODELS}
    for (a,m),arr in arrays.items():assert np.isclose(arr.mean(),scores.loc[(a,m),'ae_cal'])
    contrasts={}
    for m in MODELS:
        for a,b in [('B','A'),('C','B'),('D','C'),('D','A'),('D_same','A'),('D_same','C_same'),('C_same','B'),('D_same','D')]:
            contrasts[f'{m}:{a}-{b}']=[((a,m),1),((b,m),-1)]
    for a in ARMS:
        for m in ['dlinear','gbm','persistence']:
            contrasts[f'{a}:blocked-{m}']=[((a,'blocked'),1),((a,m),-1)]
    rows=[]
    for b in [4,8]:
        rng=np.random.default_rng(20261120+b)
        starts=rng.integers(0,n,size=(2000,int(np.ceil(n/b))))
        ix=((starts[:,:,None]+np.arange(b))%n).reshape(2000,-1)[:,:n]
        for name,terms in contrasts.items():
            delta=sum(w*arrays[k] for k,w in terms)
            bs=delta[ix].mean(1)
            lo,hi=np.quantile(bs,[.025,.975])
            rows.append(dict(contrast=name,block_weeks=b,estimate=float(delta.mean()),low=float(lo),high=float(hi),replicates=2000))
    pd.DataFrame(rows).to_csv(OUT/'paired_block_intervals.csv',index=False)
    aud=pd.read_csv(OUT/'origin_availability.csv')
    au=aud[aud.age_group=='<1']
    lag=au.groupby(['boundary','lag_weeks']).size().rename('origins').reset_index()
    lag.to_csv(OUT/'lag_counts.csv',index=False)
    delta=p.pivot(index=['model','age_group','horizon','origin'],columns='arm',values='pred_cal')
    diffs=[]
    for m in MODELS:
        for a,b in [('D','C'),('D_same','C_same')]:
            z=delta.loc[m,a]-delta.loc[m,b]
            diffs.append(dict(model=m,contrast=f'{a}-{b}',changed_predictions=int((z.abs()>1e-8).sum()),
                max_absolute_prediction_difference=float(z.abs().max()),mean_absolute_prediction_difference=float(z.abs().mean())))
    pd.DataFrame(diffs).to_csv(OUT/'vintage_prediction_changes.csv',index=False)
    releases=pd.read_csv(OUT/'ili_vintages.csv')
    report=releases.groupby('issue').agg(posted_date=('posted_date','first'),last_observation_end=('observation_end','max'))
    report['lag_days']=(pd.to_datetime(report.posted_date)-pd.to_datetime(report.last_observation_end)).dt.days
    report.to_csv(OUT/'publication_lags.csv')
    print(scores.reset_index().to_string(index=False))
    print(lag.to_string(index=False))
    print(pd.DataFrame(rows).query('block_weeks == 4 and contrast in ["blocked:D-A", "dlinear:D-A", "D:blocked-dlinear", "D_same:blocked-dlinear", "blocked:D-C"]' ).to_string(index=False))

if __name__=='__main__':main()
