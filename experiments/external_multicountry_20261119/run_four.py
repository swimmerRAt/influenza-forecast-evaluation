"""Isolated, locked four-country evaluation with an England vintage sensitivity."""
import argparse
from datetime import datetime, timezone, date
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = HERE/'run_four_20261119'
OLD = ROOT/'validation_1110/external_taiwan_20261110'
FEATURES = ['ili','delta_ili','week_sin','week_cos','days_since_peak','ili_lag1','ili_lag2','ili_lag3']
SPECS = {
    'TW': dict(country='Taiwan', ages=['0-2','3-6','7-12','13-15','16-18','19-24','25-64','65+'], weeks=105, calendar='Taiwan epidemiological W36-W35', unit='ILI visits per 1000 outpatient visits'),
    'CH': dict(country='Switzerland', ages=['0-4','5-14','15-29','30-64','65+'], weeks=104, calendar='ISO W36-W35', unit='ILI consultations per 100000 population'),
    'UK': dict(country='UK/England', ages=['total'], weeks=104, calendar='ISO W36-W35', unit='ILI consultations per 100000 registered population'),
    'AU': dict(country='Australia', ages=['total'], weeks=104, calendar='ISO year', unit='ILI cases per 1000 outpatient consultations'),
    'UK_annual': dict(country='UK/England', ages=['total'], weeks=104, calendar='ISO W36-W35', unit='ILI consultations per 100000 registered population'),
}
PRIMARY = ['TW','CH','UK','AU']
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key] = '1'
os.environ['PP_VALIDATION_PROJECT_ROOT'] = str(ROOT)
os.environ.setdefault('MPLCONFIGDIR','/tmp/ppformer_four_mpl')
sys.path.insert(0,str(ROOT/'validation_1110/vendor'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n')
    temp.replace(path)


def features(g):
    import numpy as np
    g=g.sort_values('date').copy()
    y=g.ili.to_numpy(float)
    g['days_since_peak']=[float(len(z)-1-np.nanargmax(z)) if np.isfinite(z).any() else np.nan
                          for i in range(len(y)) for z in [y[max(0,i-11):i+1]]]
    g['delta_ili']=g.ili.diff()
    for k in [1,2,3]: g[f'ili_lag{k}']=g.ili.shift(k)
    g['week_sin']=np.sin(2*np.pi*g.iso_week/52)
    g['week_cos']=np.cos(2*np.pi*g.iso_week/52)
    g['valid']=g.ili.notna() & g.ili_lag3.notna()
    return g


def prohibited(label):
    from prepare_candidates import canonical
    label=str(label).lower()
    return canonical(str(label).title()) in ['Taiwan','Switzerland','Australia'] or any(
        s in label for s in ['taiwan','taipei','nidss','switzerland','swiss','australia',
                             'united kingdom','england','scotland','wales','northern ireland']) or label in ['uk','gbr','aus','che','twn']


def initialize():
    import numpy as np
    import pandas as pd
    if RUN.exists(): raise FileExistsError('Preserve existing run; init is not an overwrite operation')
    RUN.mkdir()
    (RUN/'source').mkdir()
    for p in (OLD/'source').glob('*.py'): shutil.copy2(p,RUN/'source'/p.name)
    (RUN/'summary').mkdir()
    # Preserve the source outcome snapshots used to construct all target inputs.
    snapshots = [OLD/'inputs/kr_weekly_panel.csv',HERE/'prepared/candidate_weekly_panel.csv',
                 HERE/'audit/england_all_vintages.csv', ROOT/'rerun_1011/data/corpus_raw/who_fluid_epi.csv']
    upstream = {str(p.relative_to(ROOT)):sha(p) for p in snapshots}
    common={}; source_audit=[]
    for corpus in ['big','bignh']:
        p=ROOT/f'rerun_1011/data/panel/pretrain_{corpus}.csv'
        d=pd.read_csv(p,parse_dates=['date'])
        excluded=sorted(d.loc[d.country.map(prohibited),'country'].unique())
        d=d[(d.date < pd.Timestamp('2022-01-03')) & ~d.country.map(prohibited)].copy()
        parts=[]
        for name,g in d.groupby('country'):
            g=g.sort_values('date').copy()
            assert not g.date.duplicated().any()
            iso=g.date.dt.isocalendar()
            g['iso_week']=iso.week.astype(int)
            yw=iso.year*100+iso.week
            g.loc[~g.valid.astype(bool) | yw.between(202014,202222),'ili']=np.nan
            parts.append(features(g)[['country','date',*FEATURES,'valid']])
        common[corpus]=pd.concat(parts,ignore_index=True)
        source_audit.append(dict(corpus=corpus,original_file=str(p.relative_to(ROOT)),sha256=sha(p),
            removed_country_labels=excluded,cutoff_exclusive='2022-01-03',rows=len(common[corpus]),
            retained_labels=sorted(common[corpus].country.unique()),latest_date=str(common[corpus].date.max().date())))
    panel=pd.read_csv(HERE/'prepared/candidate_weekly_panel.csv',parse_dates=['date'])
    tw=pd.read_csv(OLD/'inputs/kr_weekly_panel.csv',parse_dates=['date'])
    who=pd.read_csv(ROOT/'rerun_1011/data/corpus_raw/who_fluid_epi.csv',low_memory=False)
    au=who[who.COUNTRY_AREA_TERRITORY.eq('Australia') & who.AGEGROUP_CODE.str.upper().eq('ALL')].copy()
    au['date']=pd.to_datetime(au.ISO_WEEKSTARTDATE)
    au=au.sort_values('date')
    assert not au.date.duplicated().any()
    assert au.ILI_OUTPATIENTS.gt(0).all() and au.ILI_CASE.between(0,au.ILI_OUTPATIENTS).all()
    assert np.all(np.diff(au.date.values)==np.timedelta64(7,'D'))
    au['ili']=1000*au.ILI_CASE/au.ILI_OUTPATIENTS
    au['iso_week']=au.ISO_WEEK.astype(int); au['season']=au.ISO_YEAR.astype(int);au['age_group']='total'
    au.loc[(au.ISO_YEAR*100+au.ISO_WEEK).between(202014,202222),'ili']=np.nan
    annual=pd.read_csv(HERE/'audit/england_all_vintages.csv',parse_dates=['date'])
    annual['priority']=annual.source.map({'uk_annual_2022_2023.ods':0,'uk_weekly_2026_46.ods':1,'uk_annual_2025_2026.ods':2})
    annual=annual[annual.ili.notna()].sort_values(['date','priority']).drop_duplicates('date',keep='last').set_index('date').ili
    jobs=[]
    for code,spec in SPECS.items():
        out=RUN/code
        for folder in ['inputs','jobs','logs','summary','baselines']:(out/folder).mkdir(parents=True,exist_ok=True)
        if code=='TW': d=tw.copy()
        elif code=='AU': d=au.copy()
        else:
            d=panel[panel.country.eq('Switzerland' if code=='CH' else 'United Kingdom') & panel.age_group.isin(spec['ages'])].copy()
            if code=='UK_annual':
                d['ili']=d.date.map(annual)
                d.loc[d.covid_mask,'ili']=np.nan
        d=d[d.season<=2025].copy()
        if code=='AU':
            # Prescore feasibility fix: no complete 2022 tuning windows survive
            # the COVID mask and causal input history. Extend tune through H1 2023.
            d.loc[d.season.eq(2023) & d.iso_week.le(26),'season']=2022
        d=pd.concat([features(g) for _,g in d.groupby('age_group',sort=False)],ignore_index=True)
        d.to_csv(out/'inputs/kr_weekly_panel.csv',index=False)
        d[['date','age_group','season','valid']].to_csv(out/'inputs/roles.csv',index=False)
        for corpus,src in common.items():src.to_csv(out/f'inputs/pretrain_{corpus}.csv',index=False)
        shutil.copy2(OLD/'inputs/gbm_parameters.json',out/'inputs/gbm_parameters.json')
        country_jobs=[dict(id=f'{ex}_A{v}_{code}_s{s}',experiment=ex,variant=v,fold=code,seed=s)
                      for s in range(5) for v in range(1,5) for ex in ['blocked','dlinear','patchtst']]
        m=dict(code=code,**spec,train_seasons=sorted(int(s) for s in d.season.unique() if s<2022),
               tune_season=2022,calibration_season=2023,test_seasons=[2024,2025],jobs=country_jobs,
               total=60,features=FEATURES,input_snapshot_hashes={p.name:sha(p) for p in (out/'inputs').iterdir()})
        if code=='AU':m['tuning_exception']='2022 plus ISO2023-W01-W26; calibration ISO2023-W27-W52'
        write_json(out/'manifest.json',m)
        jobs.extend(dict(code=code,job=j) for j in country_jobs)
    write_json(RUN/'source_audit.json',source_audit)
    write_json(RUN/'manifest.json',dict(created_at=now(),primary_codes=PRIMARY,sensitivity_codes=['UK_annual'],
        jobs=jobs,total=len(jobs),upstream_hashes=upstream,common_cutoff='2022-01-03',status='prepared_not_sealed'))
    print('PREPARED',len(jobs),'jobs',flush=True)


def setup(code):
    import numpy as np
    sys.path.insert(0,str(RUN/'source'))
    import gpu_suite as G
    import dataset as D
    import protocol as P
    from splits import Fold
    m=json.loads((RUN/code/'manifest.json').read_text())
    G.T.FEATURES=D.FEATURES=P.FEATURES=FEATURES
    G.T.AGE_GROUPS=D.AGE_GROUPS=m['ages']
    G.T.make_folds=lambda nested=True:[Fold(code,2024,2022,m['train_seasons'],2023)]
    Original=D.FoldData
    class ExternalFoldData(Original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.te_idx=np.where(np.isin(self.season,[2024,2025]) & self.valid)[0]
        def _span_ok(self,t):
            start=t-self.L+1-12
            return start>=0 and bool(self.valid[start:t+1].all()) and bool((np.diff(self.dates[start:t+1])==np.timedelta64(7,'D')).all())
    G.T.FoldData=ExternalFoldData
    D.PANEL=RUN/code/'inputs/kr_weekly_panel.csv';D._panel_cache=None
    G.INPUT_DIR=RUN/code/'inputs'
    return G,m


def audit(code):
    import numpy as np
    import pandas as pd
    G,m=setup(code);cfg=G.make_config();fold=G.T.make_folds()[0]
    out=RUN/code
    for corpus in ['big','bignh']:
        src=pd.read_csv(out/f'inputs/pretrain_{corpus}.csv',parse_dates=['date'])
        assert src.date.max()<pd.Timestamp('2022-01-03') and not src.country.map(prohibited).any()
    prepared={};scalers={};rows=[]
    for v in range(1,5):
        fds,a,sc,sp,split,ng=G.prepare(fold,v,0,'blocked',cfg)
        assert all(len(x)>0 for x in a)
        prepared[v]=a;scalers[v]=(sc,sp)
        pd.DataFrame(split).to_csv(out/f'pretraining_split_A{v}.csv',index=False)
        for row in split:
            if row['n_train'] and row['n_val']:assert row['train_dependency_end']<row['val_dependency_start']
        rows.append(dict(variant=v,train=len(a[0]),tune=len(a[3]),pretrain=len(a[6]),preval=len(a[8]),groups=ng))
    original=G.D.load_panel()
    changed=original.copy()
    held=changed.season.ge(2023)
    changed.loc[held,'ili']=changed.loc[held,'ili']*3+17
    G.D._panel_cache=pd.concat([features(g) for _,g in changed.groupby('age_group',sort=False)],ignore_index=True)
    for v in range(1,5):
        _,a,sc,sp,*_=G.prepare(fold,v,0,'blocked',cfg)
        for before,after in zip(prepared[v],a):np.testing.assert_allclose(before,after,rtol=1e-12,atol=1e-12)
        for before,after in zip(scalers[v],(sc,sp)):
            for key,value in vars(before).items():
                if isinstance(value,np.ndarray):np.testing.assert_allclose(value,getattr(after,key),rtol=1e-12,atol=1e-12)
    G.D._panel_cache=original
    keyrows=[];fdrows=[]
    for ai,age in enumerate(m['ages']):
        fd=G.T.FoldData(fold,age,seq_len=16,lag_map=cfg.lag_map)
        assert fd.dates[fd.tr_idx].max()<fd.dates[fd.va_idx].min()<fd.dates[fd.cal_idx].min()<fd.dates[fd.te_idx].min()
        assert (np.diff(fd.dates)==np.timedelta64(7,'D')).all()
        fdrows.append(dict(age_group=age,train_valid=len(fd.tr_idx),tune_valid=len(fd.va_idx),
                           train_windows=len(fd.windows('train')[0]),tune_windows=len(fd.windows('val')[0]),
                           sd=float(np.std(fd.y_train))+1e-8))
        for split,n in [('cal',26 if code=='AU' else 52),('test',m['weeks'])]:
            for h in range(1,5):
                origins,targets=fd.test_targets(h,split)
                assert len(targets)==n,(code,age,split,h,len(targets),n)
                # ILI channel at the origin contains only the previous week.
                np.testing.assert_allclose(fd.window_at(origins)[:,-1,0],fd.y[origins-1],rtol=0,atol=0)
                for t,j in zip(origins,targets):
                    keyrows.append(dict(split=split,age_group=age,horizon=h,date=str(pd.Timestamp(fd.dates[j]).date()),
                                       origin=str(pd.Timestamp(fd.dates[t]).date())))
        # Change observations at/after a test origin: delayed input must stay unchanged.
        t=int(fd.te_idx[10]);before=fd.window_at(np.array([t]))
        change=original.copy();mask=(change.age_group==age)&(change.date>=pd.Timestamp(fd.dates[t]))
        change.loc[mask,'ili']+=123
        G.D._panel_cache=pd.concat([features(g) for _,g in change.groupby('age_group',sort=False)],ignore_index=True)
        altered=G.T.FoldData(fold,age,seq_len=16,lag_map=cfg.lag_map)
        np.testing.assert_allclose(before,altered.window_at(np.array([t])),rtol=1e-12,atol=1e-12)
        G.D._panel_cache=original
    keys=pd.DataFrame(keyrows)
    assert not keys.duplicated(['split','age_group','horizon','date']).any()
    keys.to_csv(out/'expected_keys.csv',index=False)
    pd.DataFrame(fdrows).to_csv(out/'target_window_audit.csv',index=False)
    write_json(out/'preflight.json',dict(passed=True,at=now(),variants=rows,age_windows=fdrows,
        test_keys=int(keys.split.eq('test').sum()),cal_keys=int(keys.split.eq('cal').sum()),
        checks=['country exclusions','common source cutoff','chronological raw-dependency purge',
                'cal/test perturbation leaves fitting tensors and scalers invariant',
                'delayed inputs invariant to contemporaneous/future targets','complete cal/test key grid']))
    print(code,'PREFLIGHT PASSED',rows,flush=True)


def seal():
    if (RUN/'lock.json').exists():raise FileExistsError('Already sealed')
    paths=[HERE/'run_four.py',HERE/'summarize_four.py',HERE/'test_scoring.py',HERE/'FOUR_COUNTRY_PROTOCOL.md',RUN/'manifest.json',RUN/'source_audit.json']
    paths+=list((RUN/'source').glob('*.py'))
    for code in SPECS:
        out=RUN/code
        assert json.loads((out/'preflight.json').read_text())['passed']
        assert not list((out/'jobs').glob('*/complete.json'))
        paths+=list((out/'inputs').iterdir())+[out/'manifest.json',out/'preflight.json',out/'expected_keys.csv']
    write_json(RUN/'lock.json',dict(sealed_at=now(),hashes={str(p.relative_to(HERE)):sha(p) for p in paths}))
    print('SEALED',len(paths),'files')


def verify():
    m=json.loads((RUN/'lock.json').read_text())
    for name,digest in m['hashes'].items():assert sha(HERE/name)==digest, f'Changed locked file: {name}'
    return m


def baselines(code):
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    import pickle
    verify();G,m=setup(code);cfg=G.make_config();fold=G.T.make_folds()[0];out=RUN/code/'baselines'
    params=json.loads((RUN/code/'inputs/gbm_parameters.json').read_text())
    rows=[];omitted=[]
    for ai,age in enumerate(m['ages']):
        fd=G.T.FoldData(fold,age,seq_len=16,lag_map=cfg.lag_map)
        _,xt,yt=fd.windows('train');anchor=xt[:,-1,0];models=[]
        for h in range(1,5):
            model=lgb.LGBMRegressor(verbose=-1,random_state=0,n_jobs=1,**params)
            model.fit(xt.reshape(len(xt),-1),yt[:,h-1]-anchor);models.append(model)
            for split in ['cal','test']:
                origins,targets=fd.test_targets(h,split);xx=fd.window_at(origins)
                pred=np.maximum(0,model.predict(xx.reshape(len(xx),-1))+xx[:,-1,0])
                assert ((targets-52)<=origins-1).all()
                for name,values in [('gbm',pred),('persistence',xx[:,-1,0]),('seasonal52',fd.y[targets-52])]:
                    for t,j,p in zip(origins,targets,values):
                        row=dict(model=name,split=split,age_group=age,horizon=h,date=str(pd.Timestamp(fd.dates[j]).date()),
                                 origin=str(pd.Timestamp(fd.dates[t]).date()),y_true=float(fd.y[j]),y_pred=float(p),
                                 sd=float(np.std(fd.y_train))+1e-8)
                        if not np.isfinite(p):
                            assert name=='seasonal52' and split=='cal'
                            omitted.append(row);continue
                        rows.append(row)
        with (out/f'gbm_age{ai}.pkl').open('wb') as f:pickle.dump(models,f)
    pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
    write_json(out/'complete.json',dict(at=now(),parameters=params,omitted_uncalibrated_seasonal52_cal_rows=len(omitted),
        prediction_sha256=sha(out/'predictions.csv'),model_hashes={p.name:sha(p) for p in out.glob('*.pkl')}))
    print(code,'BASELINES COMPLETE',flush=True)


def schedule(workers=4):
    import fcntl
    lock=(RUN/'scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify();manifest=json.loads((RUN/'manifest.json').read_text())
    pending=[j for j in manifest['jobs'] if not (RUN/j['code']/'jobs'/j['job']['id']/'complete.json').exists()]
    running={};failed=[]
    while pending or running:
        for pid,(p,j,log) in list(running.items()):
            rc=p.poll()
            if rc is not None:
                log.close();del running[pid]
                if rc or not (RUN/j['code']/'jobs'/j['job']['id']/'complete.json').exists():failed.append(dict(task=j,returncode=rc))
                print('FINISHED',j['job']['id'],rc,flush=True)
        while pending and len(running)<workers and not failed:
            devices=[]
            for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines():
                gpu,free=map(int,line.split(','))
                if free>=3000:devices.append((sum(j.get('gpu')==gpu for _,j,_ in running.values()),-free,gpu))
            if not devices:break
            gpu=min(devices)[2]
            j=dict(pending.pop(0),gpu=gpu);log=(RUN/j['code']/'logs'/f"{j['job']['id']}.log").open('a')
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
            p=subprocess.Popen([sys.executable,'-u',__file__,'worker','--code',j['code'],'--job',j['job']['id']],env=env,stdout=log,stderr=subprocess.STDOUT)
            running[p.pid]=(p,j,log);print('STARTED',j['job']['id'],p.pid,flush=True)
        complete=sum((RUN/j['code']/'jobs'/j['job']['id']/'complete.json').exists() for j in manifest['jobs'])
        write_json(RUN/'status.json',dict(at=now(),total=len(manifest['jobs']),completed=complete,pending=len(pending),
                                       running=[j['job']['id'] for _,j,_ in running.values()],failed=failed))
        if failed and not running:raise RuntimeError(failed)
        if pending or running:time.sleep(5)
    for code in SPECS:subprocess.run([sys.executable,__file__,'baselines','--code',code],check=True)
    subprocess.run([sys.executable,str(HERE/'summarize_four.py')],check=True)
    print('ALL COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['init','audit','seal','worker','smoke','baselines','run','verify'])
    p.add_argument('--code',choices=list(SPECS));p.add_argument('--job');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='init':initialize()
    elif a.action=='audit':audit(a.code)
    elif a.action=='seal':seal()
    elif a.action=='verify':verify();print('LOCK VERIFIED')
    elif a.action=='baselines':baselines(a.code)
    elif a.action in ['worker','smoke']:
        if a.action=='worker':verify()
        G,m=setup(a.code);job=next(j for j in m['jobs'] if j['id']==a.job)
        G.run_job(job,RUN/a.code,smoke=(a.action=='smoke'))
    else:schedule(a.workers)
