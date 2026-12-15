"""Resumable GPU queue: tune -> five seeds -> lock -> evaluate -> report.

Does not terminate other users' processes. An exclusive lock prevents duplicate
launches. Any failed job stops the queue after already-running jobs finish.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from plan import MODELS,FOLDS,SEEDS,tuning_jobs,job

ROOT=Path(__file__).resolve().parent
KEY=['fold','split','age_group','horizon','date']


def atomic(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str));t.replace(p)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()


def freeze():
    path=ROOT/'manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        for k,v in old['hashes'].items():
            if sha(ROOT/k)!=v:raise RuntimeError(f'Frozen file changed: {k}')
        return old
    files=list((ROOT/'inputs').rglob('*'))+list((ROOT/'source').glob('*.py'))+list((ROOT/'vendor').rglob('*.py'))+list((ROOT/'dependencies').rglob('*.py'))
    files += [ROOT/n for n in ['adapters.py','run_job.py','plan.py','launch.py','summarize.py','controls.py','verify_results.py','smoke.py','test_reporting.py','PROTOCOL_KO.md','official_repositories.json','environment.json','verification_report.json','controls_report.json','smoke_report.json','reporting_test.json']]
    d=dict(created=now(),python=sys.executable,models=MODELS,folds=FOLDS,seeds=SEEDS,
           tuning_jobs=tuning_jobs(),search_budget_per_model_per_fold=8,
           top_candidates_replicated=2,max_training_jobs=560,
           selection='val-only: top two seed-0 settings; repeat seeds 1..4; choose best five-seed setting or equal ten-member blend on val',
           final_metric='country sMAE: equal season, age, horizon weights; five-country macro gives each country 1/5',
           hashes={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()},
           repositories=json.loads((ROOT/'official_repositories.json').read_text()))
    atomic(path,d);return d


def gpu_free():
    data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    return {int(line.split(',')[0]):int(line.split(',')[1]) for line in data.strip().splitlines()}


def korean_active():
    """Share a per-device worker cap with the already-running Korean queue."""
    path=ROOT.parent/'korea_six_models_20261123/status.json'
    try:
        status=json.loads(path.read_text())
        result={}
        for j in status.get('active',[]):
            try:os.kill(j['pid'],0)
            except ProcessLookupError:continue
            result[j['gpu']]=result.get(j['gpu'],0)+1
        return result
    except (OSError,ValueError,KeyError):return {}


def queue(jobs,stage,slots,evaluate=False):
    completion='evaluation_complete.json' if evaluate else 'complete.json'
    for j in jobs:
        folder=ROOT/'jobs'/j['id'];p=folder/completion
        if not p.exists():continue
        meta=json.loads(p.read_text())
        hashes={'predictions.csv':meta['sha256']} if evaluate else meta['hashes']
        for name,value in hashes.items():
            if sha(folder/name)!=value:raise RuntimeError(f'Completed artifact changed: {folder/name}')
    todo=[j for j in jobs if not (ROOT/'jobs'/j['id']/completion).exists()]
    running={};failures=[];total=len(jobs);started=now()
    while todo or running:
        free=gpu_free()
        other=korean_active()
        for slot,gpu in enumerate(slots):
            if failures or slot in running or not todo or free.get(gpu,0)<3072:continue
            if sum(slots[s]==gpu for s in running)+other.get(gpu,0)>=slots.count(gpu):continue
            j=todo.pop(0);logpath=ROOT/'logs'/f'{j["id"]}{"_eval" if evaluate else ""}.log'
            log=logpath.open('a')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1',
                 'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}
            cmd=[sys.executable,str(ROOT/'run_job.py'),'--job',json.dumps(j)]
            if evaluate:cmd.append('--evaluate')
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT.parent)
            running[slot]=(p,j,log,now());free[gpu]-=1536
        for slot,(p,j,log,t) in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            log.close();del running[slot]
            if rc or not (ROOT/'jobs'/j['id']/completion).exists():
                failures.append(dict(job=j['id'],returncode=rc))
                print('FAILED',j['id'],rc,flush=True)
            else:print('DONE',stage,j['id'],flush=True)
        active=[]
        for slot,(p,j,log,t) in running.items():
            prog=ROOT/'jobs'/j['id']/'progress.json'
            try:progress=json.loads(prog.read_text()) if prog.exists() else {}
            except (OSError,json.JSONDecodeError):progress={}
            active.append(dict(id=j['id'],pid=p.pid,gpu=slots[slot],started=t,progress=progress))
        done=sum((ROOT/'jobs'/j['id']/completion).exists() for j in jobs)
        atomic(ROOT/'status.json',dict(state='stopping_after_failure' if failures else 'running',
            stage=stage,started=started,updated=now(),total=total,completed=done,pending=len(todo),active=active,failures=failures))
        if failures and not running:raise RuntimeError(f'Queue stopped: {failures}')
        if todo or running:time.sleep(5)


def val_ensemble(jobs):
    ds=[pd.read_csv(ROOT/'jobs'/j['id']/'validation.csv') for j in jobs]
    first=ds[0].sort_values(KEY).reset_index(drop=True)
    for d in ds:
        d=d.sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(d[KEY],first[KEY])
        np.testing.assert_allclose(d[['y_true','sd']],first[['y_true','sd']])
    allrows=pd.concat(ds)
    e=allrows.groupby(KEY,as_index=False).agg(y_true=('y_true','first'),sd=('sd','first'),y_pred=('y_pred','mean'))
    score=e.assign(ae=(e.y_pred-e.y_true).abs()/e.sd).groupby(['age_group','horizon']).ae.mean().mean()
    return float(score)


def shortlist(tuning):
    selected=[];ranking=[]
    for model in MODELS:
        for fold in FOLDS:
            group=[j for j in tuning if j['model']==model and j['fold']==fold]
            group.sort(key=lambda j:(json.loads((ROOT/'jobs'/j['id']/'complete.json').read_text())['val_smae'],j['id']))
            for rank,j in enumerate(group):
                ranking.append(dict(model=model,fold=fold,candidate=j['spec']['candidate'],rank=rank+1,
                    val_smae=json.loads((ROOT/'jobs'/j['id']/'complete.json').read_text())['val_smae'],replicate=rank<2))
            selected += [job(model,fold,j['spec'],s) for j in group[:2] for s in SEEDS]
    pd.DataFrame(ranking).to_csv(ROOT/'tuning_ranking.csv',index=False)
    atomic(ROOT/'shortlist.json',dict(created=now(),jobs=selected))
    return selected


def lock_selection(finalists):
    selections=[];scores=[];evaluation_jobs=[]
    for model in MODELS:
        for fold in FOLDS:
            group=[j for j in finalists if j['model']==model and j['fold']==fold]
            cs=sorted(set(j['spec']['candidate'] for j in group))
            options=[(c,[j for j in group if j['spec']['candidate']==c]) for c in cs]+[('equal_top2',group)]
            scored=[(val_ensemble(js),name,js) for name,js in options]
            best=min(scored,key=lambda v:(v[0],len(v[2]),v[1]))
            for value,name,js in scored:scores.append(dict(model=model,fold=fold,option=name,members=len(js),val_smae=value,selected=name==best[1]))
            selections.append(dict(model=model,fold=fold,choice=best[1],val_smae=best[0],members=[j['id'] for j in best[2]]))
            # Evaluate all ten finalists after locking so a matched five-seed
            # single-setting sensitivity can also be reported without retraining.
            evaluation_jobs += group
    pd.DataFrame(scores).to_csv(ROOT/'validation_ensemble_selection.csv',index=False)
    atomic(ROOT/'selection_locked.json',dict(created=now(),selections=selections,
           evaluation_jobs=[j['id'] for j in evaluation_jobs],test_scoring_before_lock=False))
    return evaluation_jobs


def main():
    p=argparse.ArgumentParser();p.add_argument('--slots',default='0,0,0,0,1,1,1,1');p.add_argument('--freeze-only',action='store_true')
    a=p.parse_args();(ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=freeze()
        if a.freeze_only:return
        atomic(ROOT/'scheduler.json',dict(pid=os.getpid(),started=now(),python=sys.executable,slots=a.slots))
        try:
            slots=[int(x) for x in a.slots.split(',')]
            queue(manifest['tuning_jobs'],'tuning',slots)
            finals=shortlist(manifest['tuning_jobs'])
            queue(finals,'five_seed_finalists',slots)
            evaluation=lock_selection(finals)
            queue(evaluation,'locked_test_evaluation',slots,evaluate=True)
            subprocess.run([sys.executable,str(ROOT/'summarize.py')],check=True)
            subprocess.run([sys.executable,str(ROOT/'verify_results.py')],check=True)
            atomic(ROOT/'status.json',dict(state='complete',updated=now(),training_jobs=560,report='summary/REPORT_KO.md'))
        except Exception as e:
            old=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
            atomic(ROOT/'status.json',{**old,'state':'failed','error':repr(e),'updated':now()})
            raise


if __name__=='__main__':main()
