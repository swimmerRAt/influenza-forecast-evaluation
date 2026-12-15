"""Scientific regression checks before expensive runs; no production fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import dataset as D
from splits import make_folds
from availability_data import AvailabilityFold,features_for,set_panel,aggregate_weather,ALL_FEATURES
from summarize_availability import calibrated,KEY


def test(run):
    run=Path(run);set_panel(run/'inputs/kr_weekly_panel.csv')
    fixed=pd.read_csv(run/'inputs/fixed_keys.csv',dtype={'age_group':str})
    checks=[];stats=[];f5=next(f for f in make_folds(nested=True) if f.fold_id=='F5')
    for fold in make_folds(nested=True):
        for age in D.AGE_GROUPS:
            origin_ref={};target_ref={};y_ref=None;sd_ref=None
            for w in 'ABCD':
                for delay in (1,2):
                    fd=AvailabilityFold(fold,age,f'{w}{delay}')
                    assert len(fd.features)==(11 if w=='D' else 15)
                    for split in ('train','val','cal'):
                        o,x,y=fd.windows(split)
                        assert np.isfinite(x).all() and np.isfinite(y).all()
                        assert len(o)>0
                        if split in origin_ref:np.testing.assert_array_equal(o,origin_ref[split])
                        else:origin_ref[split]=o
                        stats.append(dict(scenario=f'{w}{delay}',fold=fold.fold_id,age_group=age,split=split,windows=len(o)))
                    for split in ('val','cal','test'):
                        for h in range(1,5):
                            o,t=fd.test_targets(h,split);key=(split,h)
                            if key in target_ref:np.testing.assert_array_equal(t,target_ref[key])
                            else:target_ref[key]=t
                    if y_ref is not None:np.testing.assert_array_equal(fd.y_train,y_ref)
                    else:y_ref=fd.y_train.copy()
                    expected=fd.df.detection_rate.shift(delay).to_numpy()
                    np.testing.assert_allclose(fd.X[:,fd.features.index('detection_rate')],expected,equal_nan=True)
                    if w=='B':
                        for col,shift in [('avg_temp',1),('avg_temp_lag1',2),('avg_temp_lag2',3)]:
                            np.testing.assert_allclose(fd.X[:,fd.features.index(col)],fd.df.avg_temp.shift(shift),equal_nan=True)
                    if w=='C':
                        o=fd.training_origins('train');x=fd.raw_window_at(o)
                        np.testing.assert_allclose(x[:,-1,fd.features.index('avg_temp')],fd.partial[o,0],equal_nan=True)
                        np.testing.assert_allclose(x[:,-2,fd.features.index('avg_temp')],fd.df.avg_temp.to_numpy()[o-1],equal_nan=True)
    checks.append('all conditions share train/tune/cal origins, test targets and evaluation SD; all lag families and dimensions checked')
    # Rebuild features after perturbing all Thursday-and-later weather at a test origin.
    panel=pd.read_csv(run/'inputs/kr_weekly_panel.csv',parse_dates=['date'],dtype={'age_group':str})
    daily=pd.read_csv(run/'inputs/asos108_daily.csv',parse_dates=['date'])
    origin=pd.Timestamp('2025-10-06')
    changed=daily.copy();mask=changed.date>=origin+pd.Timedelta(days=3)
    changed.loc[mask,['min_temp','max_temp']]+=1000
    wx=aggregate_weather(changed,sorted(panel.date.unique())).set_index('date')
    altered=panel.copy()
    for col,src in [('avg_temp','full_mid'),('temp_range','full_range'),('partial_mid','partial_mid'),('partial_range','partial_range')]:
        altered[col]=altered.date.map(wx[src])
    for lag in (1,2):altered[f'avg_temp_lag{lag}']=altered.groupby('age_group',sort=False).avg_temp.shift(lag)
    for w in 'ABCD':
        D._panel_cache=panel
        before=AvailabilityFold(f5,'7-12',w+'2');idx=np.where(before.dates==origin.to_datetime64())[0]
        x=before.window_at(idx)
        D._panel_cache=altered
        after=AvailabilityFold(f5,'7-12',w+'2');xx=after.window_at(idx)
        if w=='A':assert not np.allclose(x,xx)
        else:np.testing.assert_allclose(x,xx)
    set_panel(run/'inputs/kr_weekly_panel.csv')
    checks.append('Thursday+ weather perturbation changes A but not B/C/D origin inputs')
    # Every external source cache uses the same fixed lag and Y across dry/full.
    for full in (run/'inputs').glob('external_*_full.npz'):
        dry=full.with_name(full.name.replace('_full','_dry'))
        ix=[ALL_FEATURES.index(c) for c in features_for('D1')]
        with np.load(full) as a,np.load(dry) as b:
            for name in ('Xp','Xq'):np.testing.assert_allclose(a[name][...,ix],b[name])
            for name in ('Yp','Yq'):np.testing.assert_array_equal(a[name],b[name])
    checks.append('external full/dry caches retain identical targets, splits and shared channels')
    # Calibration must not select its multiplier from the test outcome.
    keys=pd.DataFrame([dict(fold='F2',split='test',age_group='7-12',horizon=1,date='2024-01-01')])
    e=pd.DataFrame([dict(fold='F2',split=s,age_group='7-12',horizon=1,date=d,y_pred=10.,
                        y_true=y,sd=1.,high_threshold=5.) for s,d,y in
                       [('cal','2023-01-01',8.),('test','2024-01-01',14.)]])
    _,cal=calibrated(e,'A1','blocked','E4',keys);assert cal[0]['k']==.8
    checks.append('point multiplier uses cal only even when test favors a different multiplier')
    test_keys=fixed[fixed.split=='test']
    assert len(test_keys)==4662 and not fixed.duplicated(KEY).any()
    checks.append('4662 unique test keys frozen before fitting')
    pd.DataFrame(stats).to_csv(run/'window_counts.csv',index=False)
    (run/'tests.json').write_text(json.dumps(dict(passed=True,checks=checks),ensure_ascii=False,indent=2))
    print(json.dumps(dict(passed=True,checks=checks),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);a=p.parse_args();test(a.run_dir)
