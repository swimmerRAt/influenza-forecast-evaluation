"""Immutable inputs/source, resumable GPU/CPU queues and automatic scoring."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parent.parent
SCENARIOS=[f'{w}{d}' for w in 'ABCD' for d in (1,2)]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)


def provenance(run):
    import pandas as pd
    keys=pd.read_csv(run/'inputs/fixed_keys.csv')
    rows=[]
    for scenario in SCENARIOS:
        for origin in sorted(keys.origin.unique()):
            t=pd.Timestamp(origin);issue=t+pd.Timedelta(days=3,hours=18)
            day={'A':6,'B':-1,'C':2,'D':None}[scenario[0]]
            weather_end=t+pd.Timedelta(days=day,hours=23,minutes=59,seconds=59) if day is not None else None
            weather_available=t+pd.Timedelta(days=day+1,hours=10) if day is not None else None
            rows.append(dict(scenario=scenario,origin=origin,issue_at=issue.tz_localize('Asia/Seoul').isoformat(),
                ili_observation_end=str((t-pd.Timedelta(days=2)).date()),
                detection_observation_end=str((t-pd.Timedelta(days=7*int(scenario[1])-5)).date()),
                weather_observation_end=weather_end.isoformat() if weather_end is not None else '',
                weather_available_at_assumed=weather_available.isoformat() if weather_available is not None else '',
                latest_weather_days=3 if scenario[0]=='C' else 0 if scenario[0]=='D' else 7,
                beyond_issue=bool(weather_available>issue) if weather_available is not None else False,
                timestamp_status='assumed schedule; final-vintage observations; historical release times unverified'))
    p=pd.DataFrame(rows);assert not p[p.scenario.str[0]!='A'].beyond_issue.any()
    p.to_csv(run/'inputs/availability_audit.csv',index=False)
    pd.DataFrame([
        dict(source='KDCA',url='https://www.kdca.go.kr/bbs/eng/189/225993/download.do',verified='Thursday update of previous Sun-Sat week (2025 announcement)',unknown='exact clock time and historical exceptions'),
        dict(source='KMA',url='https://data.kma.go.kr/data/grnd/selectAsosRltmList.do?pgmNo=36',verified='previous day data available after 10:00 per current guidance',unknown='historical release/version timestamps'),
        dict(source='WHO FluNet',url='https://www.who.int/tools/flunet',verified='weekly updates',unknown='Korean series publication timestamps; 1/2-week lags are scenarios')
    ]).to_csv(run/'inputs/release_evidence.csv',index=False)


def init(run):
    import numpy as np
    import pandas as pd
    if run.exists(): raise FileExistsError(run)
    for name in ('source','inputs','logs'): (run/name).mkdir(parents=True,exist_ok=True)
    for path in (ROOT/'rerun_1011/src').glob('*.py'): shutil.copy2(path,run/'source'/path.name)
    for name in ('gpu_suite.py','experiment.py'):
        shutil.copy2(ROOT/'validation_1110'/name,run/'source'/name)
    for path in (ROOT/'availability_1111').glob('*.py'): shutil.copy2(path,run/'source'/path.name)
    sys.path.insert(0,str(run/'source'))
    from availability_data import aggregate_weather,AvailabilityFold,set_panel,key_rows,features_for
    from splits import make_folds
    import dataset as D
    import train as T
    from experiment import clean_windows
    from loss_zoo import conditions
    shutil.copy2(ROOT/'availability_1111/asos108_daily.csv',run/'inputs/asos108_daily.csv')
    for name in ('pretrain_big.csv','pretrain_bignh.csv'):
        shutil.copy2(ROOT/'rerun_1011/data/panel'/name,run/'inputs'/name)
    source=ROOT/'rerun_1011/data/panel/kr_weekly_panel.csv'
    shutil.copy2(source,run/'inputs/kr_weekly_panel_legacy.csv')
    old=pd.read_csv(source,parse_dates=['date'],dtype={'age_group':str})
    daily=pd.read_csv(run/'inputs/asos108_daily.csv',parse_dates=['date'])
    wx=aggregate_weather(daily,sorted(old.date.unique())).set_index('date')
    rebuilt=old.copy()
    for col,src in [('min_temp','full_min'),('max_temp','full_max'),('avg_temp','full_mid'),
                    ('temp_range','full_range'),('partial_mid','partial_mid'),('partial_range','partial_range'),
                    ('partial_days','partial_days')]:
        rebuilt[col]=rebuilt.date.map(wx[src])
    for lag in (1,2): rebuilt[f'avg_temp_lag{lag}']=rebuilt.groupby('age_group',sort=False).avg_temp.shift(lag)
    rebuilt.to_csv(run/'inputs/kr_weekly_panel.csv',index=False)
    audit=old[old.age_group=='<1'][['date','min_temp','max_temp','avg_temp','temp_range']].set_index('date').join(wx)
    for col,new in [('min_temp','full_min'),('max_temp','full_max'),('avg_temp','full_mid'),('temp_range','full_range')]:
        audit[f'diff_{col}']=audit[new]-audit[col]
    audit.to_csv(run/'inputs/weather_weekly_audit.csv')
    diff=not np.allclose(old[['avg_temp','temp_range']].values,rebuilt[['avg_temp','temp_range']].values,equal_nan=True)
    scenarios=SCENARIOS+(['L1'] if diff else [])
    set_panel(run/'inputs/kr_weekly_panel.csv')
    keys=[]; windows=[]
    for fold in make_folds(nested=True):
        for age in D.AGE_GROUPS:
            fd=AvailabilityFold(fold,age,'A2');keys+=key_rows(fold,fd)
            for split in ('train','val','cal'):
                for t in fd.training_origins(split):
                    windows.append(dict(fold=fold.fold_id,age_group=age,split=split,
                                        origin=str(pd.Timestamp(fd.dates[t]).date())))
    keys=pd.DataFrame(keys);assert len(keys[keys.split=='test'])==4662
    keys.to_csv(run/'inputs/fixed_keys.csv',index=False)
    pd.DataFrame(windows).to_csv(run/'inputs/fixed_training_origins.csv',index=False)
    # External lag is fixed at ILI=1, detection=1 in every Korean scenario.
    cfg=T.TrainConfig(anchor=True,protocol='P1b_realtime',nested_folds=True,**dict(conditions())['C_pinball75'])
    for fold in make_folds(nested=True):
        fds=[(i,AvailabilityFold(fold,a,'A2')) for i,a in enumerate(D.AGE_GROUPS)]
        _,y,_=T.collect(fds,'train')
        cutoff=fds[0][1].df.loc[fds[0][1].te_idx[0],'date']
        for source in ('big','bignh'):
            data=pd.read_csv(run/'inputs'/f'pretrain_{source}.csv',parse_dates=['date'])
            data=data[data.date<cutoff]
            for mode,scenario in [('full','A1'),('dry','D1')]:
                T.FEATURES=features_for(scenario)
                ((xp,yp),(xq,yq)),split_audit=clean_windows(data,cfg,y)
                dest=run/'inputs'/f'external_{fold.fold_id}_{source}_{mode}.npz'
                np.savez_compressed(dest,Xp=xp,Yp=yp,Xq=xq,Yq=yq)
                write_json(dest.with_suffix('.json'),split_audit)
                print('CACHE',dest.name,xp.shape,xq.shape,flush=True)
    provenance(run)
    jobs=[dict(id=f'{s}_{m}_A{v}_{f}_s{seed}',scenario=s,experiment=m,variant=v,fold=f,seed=seed)
        for seed in range(5) for v in range(1,5) for f in ('F5','F2','F3','F4')
        for s in scenarios for m in ('blocked','dlinear')]
    baseline_jobs=[dict(scenario=s,fold=f,id=f'{s}_{f}') for s in scenarios for f in ('F2','F3','F4','F5')]
    write_json(run/'manifest.json',dict(created_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        project=str(ROOT),python=sys.executable,jobs=jobs,baseline_jobs=baseline_jobs,scenarios=scenarios,
        total=len(jobs),test_keys=4662,source_hashes={p.name:sha(p) for p in (run/'source').glob('*.py')},
        input_snapshot_hashes={p.name:sha(p) for p in (run/'inputs').iterdir()},
        raw_weather_hashes={p.name:sha(p) for p in (ROOT/'availability_1111/raw_weather').iterdir()},
        design_sha256=sha(ROOT/'docs/PPFormer_정보가용성_추가실험설계_20261111.md'),
        issue_rule='Thursday 18:00 Asia/Seoul, assumed; final-vintage retrospective',
        external_lags={'ili':1,'detection_rate':1},bridge_required=diff,
        gbm_final_fit='train only, unlike legacy train+val final fitting; preserves reserved seasons',
        scope='Retrospective information-availability analysis; not prospective validation'))
    print('INITIALIZED',run,len(jobs),'neural jobs',len(baseline_jobs),'GBM jobs',flush=True)


def schedule(run,gpu,workers,cpu_workers,smoke=False):
    lock=(run/'scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((run/'manifest.json').read_text())
    for folder,key in [('source','source_hashes'),('inputs','input_snapshot_hashes')]:
        for name,expected in manifest[key].items():
            if sha(run/folder/name)!=expected: raise ValueError(f'Changed {folder}/{name}')
    if not smoke:
        report=json.loads((run/'tests.json').read_text());assert report['passed']
        status=json.loads((run/'smoke_status.json').read_text())
        assert status['completed']==status['total'] and not status['failed']
    jobs=manifest['jobs'];cpu=manifest['baseline_jobs']
    if smoke:
        jobs=[j for j in jobs if j['seed']==0 and j['fold']=='F5' and
              (j['variant']==1 or (j['scenario'] in ('C2','D2') and j['variant']==4))]
        cpu=[j for j in cpu if j['fold']=='F5' and j['scenario'] in ('A1','C2','D2')]
    base=run/('smoke' if smoke else 'jobs');cb=run/('baseline_smoke' if smoke else 'baselines')
    pending=[('gpu',j) for j in jobs if not (base/j['id']/'complete.json').exists()]
    pending += [('cpu',j) for j in cpu if not (cb/j['id']/'complete.json').exists()]
    running={};failed=[];total=len(jobs)+len(cpu);stop=False
    while pending or running:
        for pid,(p,kind,j,log) in list(running.items()):
            rc=p.poll()
            if rc is not None:
                log.close();dest=base if kind=='gpu' else cb
                if rc or not (dest/j['id']/'complete.json').exists():
                    failed.append(dict(job=j['id'],kind=kind,returncode=rc));stop=True
                del running[pid];print('FINISHED',kind,j['id'],rc,flush=True)
        if not stop:
            free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free',
                '--format=csv,noheader,nounits'],text=True).strip())
            for kind,limit in [('gpu',workers),('cpu',cpu_workers)]:
                active=sum(v[1]==kind for v in running.values())
                while active<limit:
                    idx=next((i for i,(k,j) in enumerate(pending) if k==kind),None)
                    if idx is None or (kind=='gpu' and free<4000): break
                    _,job=pending.pop(idx)
                    log=(run/'logs'/f'{"smoke_" if smoke else ""}{kind}_{job["id"]}.log').open('a')
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',
                        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                        PYTHONUNBUFFERED='1',PP_VALIDATION_PROJECT_ROOT=manifest['project'])
                    if kind=='gpu':
                        cmd=[sys.executable,'-u',str(run/'source/availability_job.py'),'--run-dir',str(run),'--job',job['id']]
                    else:
                        cmd=[sys.executable,'-u',str(run/'source/availability_baseline.py'),'--run-dir',str(run),
                            '--scenario',job['scenario'],'--fold',job['fold']]
                    if smoke:cmd.append('--smoke')
                    p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                    running[p.pid]=(p,kind,job,log);active+=1
                    if kind=='gpu':free-=2000
                    print('LAUNCHED',kind,job['id'],p.pid,flush=True)
        completed=sum((base/j['id']/'complete.json').exists() for j in jobs)+sum((cb/j['id']/'complete.json').exists() for j in cpu)
        write_json(run/('smoke_status.json' if smoke else 'status.json'),dict(
            updated_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),scheduler_pid=os.getpid(),
            total=total,completed=completed,pending=len(pending),failed=failed,
            running=[dict(pid=p,kind=v[1],job=v[2]['id']) for p,v in running.items()]))
        if stop and not running:raise RuntimeError(f'Queue stopped: {failed}')
        if pending or running:time.sleep(5)
    if not smoke:
        subprocess.run([sys.executable,str(run/'source/summarize_availability.py'),'--run-dir',str(run)],check=True)
    print('ALL COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['init','run','smoke','status'])
    p.add_argument('--run-dir',required=True);p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--cpu-workers',type=int,default=4)
    a=p.parse_args();run=Path(a.run_dir).resolve()
    if a.action=='init':init(run)
    elif a.action=='status':print((run/'status.json').read_text())
    else:schedule(run,a.gpu,a.workers,a.cpu_workers,a.action=='smoke')
