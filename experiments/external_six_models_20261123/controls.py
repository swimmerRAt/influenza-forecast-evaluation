"""Pre-fit scientific controls on the actual target/source tensors."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def prohibited(label):
    words=set(re.findall(r'[a-z]+',str(label).lower()))
    return bool(words & {'taiwan','taipei','nidss','twn','tw','switzerland','swiss','che','ch',
        'portugal','portuguese','prt','pt','france','french','fra','fr','england','scotland','wales',
        'kingdom','gbr','uk','australia','australian','aus','au'}) or 'northern ireland' in str(label).lower()


def features(g):
    g=g.sort_values('date').copy();y=g.ili.to_numpy(float)
    g['days_since_peak']=[float(len(z)-1-np.nanargmax(z)) if np.isfinite(z).any() else np.nan
                         for i in range(len(y)) for z in [y[max(0,i-11):i+1]]]
    g['delta_ili']=g.ili.diff()
    for k in [1,2,3]:g[f'ili_lag{k}']=g.ili.shift(k)
    g['week_sin']=np.sin(2*np.pi*g.iso_week/52);g['week_cos']=np.cos(2*np.pi*g.iso_week/52)
    g['valid']=g.ili.notna() & g.ili_lag3.notna()
    return g


def audit():
    import run_job as R
    from plan import FOLDS,candidates,job
    rows=[]
    for corpus in ['big','bignh']:
        d=pd.read_csv(ROOT/'inputs'/f'pretrain_{corpus}.csv',parse_dates=['date'])
        assert not d.country.map(prohibited).any()
        assert d.date.max()<pd.Timestamp('2022-01-03')
        assert not d.loc[d.valid.astype(bool),'ili'].isna().any()
    for code in FOLDS:
        m=R.configure_target(code)
        originals={}
        # Both source corpora, joint and non-joint, and target-only paths.
        specs=[('PP-Former',c) for c in candidates('PP-Former')[:4]]+[('PatchTST',candidates('PatchTST')[0])]
        for model,spec in specs:
            j=job(model,code,spec,0);p=R.prepare(j);originals[j['id']]=(j,p)
            cfg,fds,a,sc,sd,source,sp,split,ng,cutoff=p
            assert len(a[0]) and len(a[3]) and a[0].shape[-1]==8
            assert ng==len(m['ages'])+int(spec['joint'])
            for r in split:
                assert r['raw_dependency_overlap']==0
                if r['train_dependency_end'] and r['val_dependency_start']:
                    assert r['train_dependency_end']<r['val_dependency_start']
        cfg,fds,*_=next(iter(originals.values()))[1]
        original=R.D.load_panel();changed=original.copy()
        changed.loc[changed.season>=2023,'ili']=changed.loc[changed.season>=2023,'ili']*3+17
        R.D._panel_cache=pd.concat([features(g) for _,g in changed.groupby('age_group',sort=False)])
        try:
            for j,before in originals.values():
                after=R.prepare(j)
                for x,y in zip(before[2],after[2]):np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
                for si in [3,6]:
                    if before[si] is not None:
                        for k,v in vars(before[si]).items():
                            if isinstance(v,np.ndarray):np.testing.assert_allclose(v,getattr(after[si],k),rtol=1e-12,atol=1e-12)
                if before[5] is not None:
                    for x,y in zip(before[5],after[5]):np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
        finally:R.D._panel_cache=original
        keys=[]
        for _,fd in fds:
            assert fd.dates[fd.tr_idx].max()<fd.dates[fd.va_idx].min()<fd.dates[fd.cal_idx].min()<fd.dates[fd.te_idx].min()
            pools=[set(fd._pool(s)) for s in ['train','val','cal','test']]
            for i,pool in enumerate(pools):
                for q in pools[i+1:]:assert not pool&q
            for split in ['train','val']:
                o,x,y=fd.windows(split);pool=set(fd._pool(split))
                assert all(t+h in pool for t in o for h in range(1,5))
            for split in ['val','cal','test']:
                for h in range(1,5):
                    o,ts=fd.test_targets(h,split)
                    np.testing.assert_array_equal(fd.window_at(o)[:,-1,0],fd.y[o-1])
                    keys += [dict(fold=code,split=split,age_group=fd.age,horizon=h,
                                  date=str(pd.Timestamp(fd.dates[t]).date()),season=int(fd.season[t]),
                                  origin=str(pd.Timestamp(fd.dates[r]).date())) for r,t in zip(o,ts)]
            t=int(fd.te_idx[10]);before=fd.window_at(np.array([t]));changed=original.copy()
            changed.loc[(changed.age_group==fd.age)&(changed.date>=pd.Timestamp(fd.dates[t])),'ili']+=123
            R.D._panel_cache=pd.concat([features(g) for _,g in changed.groupby('age_group',sort=False)])
            try:
                altered=R.ExternalFoldData(fd.fold,fd.age,seq_len=16,lag_map=cfg.lag_map)
                np.testing.assert_allclose(before,altered.window_at(np.array([t])),rtol=1e-12,atol=1e-12)
            finally:R.D._panel_cache=original
        keys=pd.DataFrame(keys);assert not keys.duplicated(R.KEY).any()
        archive=pd.read_csv(ROOT/'inputs'/code/'expected_keys.csv')
        names=['split','age_group','horizon','date','origin']
        own=keys[keys.split.isin(['cal','test'])][names].sort_values(names).reset_index(drop=True)
        pd.testing.assert_frame_equal(own,archive[names].sort_values(names).reset_index(drop=True))
        keys.to_csv(ROOT/'inputs'/code/'fixed_keys.csv',index=False)
        rows.append(dict(country=code,ages=len(m['ages']),test_keys=int(keys.split.eq('test').sum()),
                         cal_keys=int(keys.split.eq('cal').sum()),val_keys=int(keys.split.eq('val').sum()),
                         checks_passed=True))
        print('CONTROLS PASSED',rows[-1],flush=True)
    R.atomic(ROOT/'controls_report.json',dict(passed=True,countries=rows,checks=[
        'all five target countries excluded from both source corpora; source precedes tuning',
        'disjoint chronological source raw dependencies and target split outcomes',
        'cal/test perturbations cannot alter train/validation/source tensors or scalers',
        'contemporaneous/future outcomes cannot alter delayed origin inputs',
        'exact archived cal/test keys; variable target age counts; eight common features']))


if __name__=='__main__':audit()
