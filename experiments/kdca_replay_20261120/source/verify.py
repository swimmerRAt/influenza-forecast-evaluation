"""Independent source/date checks, future-mutation test, prediction aggregation."""
from pathlib import Path
import hashlib,json,re,tempfile
import numpy as np
import pandas as pd
import replay as R
ROOT=R.ROOT;OUT=R.OUT

def main():
    checks={}
    releases=json.loads((ROOT/'release_manifest.json').read_text())
    for r in releases:
        stem=f"{r['year']}w{r['week']:02d}"
        pdf=ROOT/'raw'/f'{stem}.pdf'
        assert R.sha(pdf)==r['sha256']
        txt=(ROOT/'raw'/f'{stem}.txt').read_text()
        pat=rf"{r['year']}년도\s*{r['week']}주차\s*\((\d+)\.(\d+)\.\s*[~～]\s*(\d+)\.(\d+)\."
        mt=re.search(pat,txt);assert mt,(stem,'date header absent')
        sm,sd,em,ed=map(int,mt.groups())
        lab=pd.Timestamp.fromisocalendar(r['year'],r['week'],1)
        start,end=lab-pd.Timedelta(days=1),lab+pd.Timedelta(days=5)
        assert (start.month,start.day,end.month,end.day)==(sm,sd,em,ed)
    checks['pdf_hash_and_observation_date_checks']=len(releases)
    _,x,md=R.construct(write=False)
    # Change every post-origin ILI/weather observation and later-release value.
    # Recompute all panel-derived ILI fields so the mutation is internally coherent.
    panel=pd.read_csv(R.OLD/'inputs/kr_weekly_panel.csv',parse_dates=['date'])
    first=R.ORIGINS[0]
    panel.loc[panel.date>=first,'ili']+=12345
    for _,inds in panel.groupby('age_group',sort=False).groups.items():
        idx=list(inds);derived=R.derive(panel.loc[idx,'ili'].to_numpy())
        for col in R.ILI:panel.loc[idx,col]=derived[col].to_numpy()
    for col in R.WEATHER:panel.loc[panel.date>=first,col]+=999
    vint=pd.read_csv(OUT/'ili_vintages.csv',parse_dates=['date','posted_date'])
    vint.loc[vint.posted_date>first+pd.Timedelta(days=3),'ili']+=54321
    with tempfile.TemporaryDirectory(prefix='kdca_future_test_') as tmp:
        path=Path(tmp)/'panel.csv';panel.to_csv(path,index=False)
        _,xm,mm=R.construct(panel=path,vintage=vint,write=False)
    assert md.equals(mm)
    firstmask=md.origin==str(first.date())
    for arm in ['B','C','D','C_same','D_same']:
        ix=firstmask&(md.arm==arm)
        delta=np.abs(x[ix]-xm[ix])
        print('MUTATION',arm,'max delta',delta.max(),'feature',R.FEATURES[np.unravel_index(delta.argmax(),delta.shape)[-1]],flush=True)
        assert np.allclose(x[ix],xm[ix],rtol=0,atol=1e-12),('future mutation changed past inputs',arm,float(delta.max()))
    assert not np.array_equal(x[firstmask&(md.arm=='A')],xm[firstmask&(md.arm=='A')]),'positive control failed'
    checks['post_origin_mutation_invariance_B_C_D_and_same_day']=True
    checks['full_weather_A_positive_control_changes']=True
    p=pd.read_csv(OUT/'predictions.csv')
    m=pd.read_csv(OUT/'member_predictions.csv')
    keys=['arm','model','age_group','horizon','date','origin']
    agg=m.groupby(keys).y_pred.mean()
    merged=p.set_index(keys).join(agg.rename('recomputed'),how='inner')
    assert len(merged)==2*6*672
    assert np.allclose(merged.y_pred,merged.recomputed,atol=1e-10)
    checks['independent_member_mean']=True
    scores=pd.read_csv(OUT/'scores.csv')
    for row in scores.itertuples(index=False):
        z=p[(p.arm==row.arm)&(p.model==row.model)]
        a=np.mean([np.mean(np.abs(c.pred_cal-c.y_true)/c.sd) for _,c in z.groupby(['age_group','horizon'])])
        assert abs(a-row.ae_cal)<1e-12
    checks['independent_metric_recomputation']=True
    # Source provenance must obey the corresponding calendar cutoff.
    q=pd.read_csv(OUT/'input_release_provenance.csv',parse_dates=['origin','posted_date','observation_date'])
    issue=q.origin+pd.Timedelta(days=3)
    assert (q.loc[q.boundary=='strict','posted_date']<issue[q.boundary=='strict']).all()
    assert (q.loc[q.boundary=='same','posted_date']<=issue[q.boundary=='same']).all()
    assert (q.observation_date<q.origin).all()
    checks['input_source_cutoff_checks']=True
    checks['all_passed']=True
    checks['replay_checks']=json.loads((OUT/'replay_checks.json').read_text())
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
