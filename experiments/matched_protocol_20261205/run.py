"""Resumable queue for matched final-model controls and six ablations."""
import argparse
import copy
import fcntl
import os
import subprocess
import sys
import time
from common import *

sys.path.insert(0,str(SOURCE))
from plan import candidates, job as make_job

def setup():
    source_manifest=js(SOURCE/'manifest.json')
    for path,value in source_manifest['hashes'].items():
        assert sha(SOURCE/path)==value, path
    arms=VARIANTS+['l2_p0','l3_pooled','reference']
    for arm in arms:
        root=HERE/'arms'/arm
        for directory in ['jobs','logs','job_specs','smoke']:(root/directory).mkdir(parents=True,exist_ok=True)
        for directory in ['inputs','source']:
            target=root/directory
            if not target.exists():target.symlink_to(SOURCE/directory,target_is_directory=True)
    hashes={str((SOURCE/p).relative_to(ROOT)):v for p,v in source_manifest['hashes'].items()}
    for name in ['common.py','worker.py','run.py','PROTOCOL_KO.md','controls.py']:
        hashes[str((HERE/name).relative_to(ROOT))]=sha(HERE/name)
    hashes[str((SOURCE/'selection_locked.json').relative_to(ROOT))]=sha(SOURCE/'selection_locked.json')
    if (HERE/'manifest.json').exists():
        old=js(HERE/'manifest.json');assert old['hashes']==hashes,'Frozen code changed'
    else:dump(HERE/'manifest.json',dict(created=now(),hashes=hashes,retrospective=True))

def init_spec(arm,j):
    j=copy.deepcopy(j)
    if arm=='noanchor':j['spec']['anchor']=False
    dump(HERE/'arms'/arm/'job_specs'/f'{j["id"]}.json',j)
    return dict(arm=arm,job=j)

def reuse_for_l3(j):
    out=HERE/'arms/l3_pooled/jobs'/j['id'];out.mkdir(exist_ok=True)
    src=SOURCE/'jobs'/j['id']
    if not (src/'complete.json').exists():return
    meta=js(src/'complete.json')
    for name,value in meta['hashes'].items():assert sha(src/name)==value
    names=['model.pt','complete.json','validation.csv','pretrained.pt','source_split_audit.csv']
    if (src/'evaluation_complete.json').exists():
        assert sha(src/'predictions.csv')==js(src/'evaluation_complete.json')['sha256']
        names+=['predictions.csv','evaluation_complete.json']
    for name in names:
        if (src/name).exists() and not (out/name).exists():(out/name).symlink_to(src/name)

def gpu_free():
    data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    return {int(line.split(',')[0]):int(line.split(',')[1]) for line in data.strip().splitlines()}

def queue(tasks,stage,slots,evaluate=False,smoke=False):
    end='evaluation_complete.json' if evaluate else 'complete.json'
    folder='smoke' if smoke else 'jobs'
    def path(task):return HERE/'arms'/task['arm']/folder/task['job']['id']
    for t in tasks:
        out=path(t)
        if not (out/end).exists():continue
        meta=js(out/end)
        hashes={'predictions.csv':meta['sha256']} if evaluate else meta['hashes']
        for name,value in hashes.items():assert sha(out/name)==value
    todo=[t for t in tasks if not (path(t)/end).exists()]
    running={};failures=[]
    while todo or running:
        free=gpu_free()
        for slot,gpu in enumerate(slots):
            if slot in running or failures or not todo or free.get(gpu,0)<4096:continue
            t=todo.pop(0);j=t['job'];arm=t['arm']
            logpath=HERE/'arms'/arm/'logs'/f'{j["id"]}_{stage}.log';log=logpath.open('a')
            command=[sys.executable,str(HERE/'worker.py'),'--arm',arm,'--job-file',str(HERE/'arms'/arm/'job_specs'/f'{j["id"]}.json')]
            if evaluate:command.append('--evaluate')
            if smoke:command.append('--smoke')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                 'OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}
            p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=env)
            running[slot]=(p,t,log);free[gpu]-=2048
        for slot,(p,t,log) in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            log.close();del running[slot]
            if rc or not (path(t)/end).exists():
                failures.append(dict(arm=t['arm'],job=t['job']['id'],returncode=rc))
                print('FAILED',failures[-1],flush=True)
            else:print('DONE',stage,t['arm'],t['job']['id'],flush=True)
        active=[]
        for slot,(p,t,_) in running.items():
            try:progress=js(path(t)/'progress.json')
            except (OSError,ValueError):progress={}
            active.append(dict(arm=t['arm'],job=t['job']['id'],pid=p.pid,gpu=slots[slot],progress=progress))
        dump(HERE/'status.json',dict(state='stopping_after_failure' if failures else 'running',stage=stage,
             updated=now(),total=len(tasks),completed=sum((path(t)/end).exists() for t in tasks),
             pending=len(todo),active=active,failures=failures))
        if failures and not running:raise RuntimeError(str(failures))
        if todo or running:time.sleep(5)

def pooled_shortlist():
    tasks=[];ranking=[]
    for model in MODELS:
        ranked=[]
        for spec in candidates(model):
            vals=[js(SOURCE/'jobs'/make_job(model,f,spec,0)['id']/'complete.json')['val_smae'] for f in FOLDS]
            ranked.append((float(np.mean(vals)),spec['candidate'],spec))
        ranked.sort(key=lambda x:(x[0],x[1]))
        for rank,(value,c,spec) in enumerate(ranked):
            ranking.append(dict(model=model,candidate=c,pooled_val_smae=value,rank=rank+1,shortlisted=rank<2))
            if rank<2:
                for f in FOLDS:
                    for seed in range(5):
                        j=make_job(model,f,spec,seed);reuse_for_l3(j);tasks.append(init_spec('l3_pooled',j))
    pd.DataFrame(ranking).to_csv(HERE/'l3_tuning_ranking.csv',index=False)
    dump(HERE/'arms/l3_pooled/shortlist.json',dict(created=now(),tasks=tasks))
    return tasks

def ablation_shortlist(tuning):
    tasks=[];ranking=[]
    for arm in VARIANTS:
        for fold in FOLDS:
            group=[t for t in tuning if t['arm']==arm and t['job']['fold']==fold]
            ranked=sorted(group,key=lambda t:(js(HERE/'arms'/arm/'jobs'/t['job']['id']/'complete.json')['val_smae'],t['job']['id']))
            for rank,t in enumerate(ranked):
                j=t['job'];value=js(HERE/'arms'/arm/'jobs'/j['id']/'complete.json')['val_smae']
                ranking.append(dict(arm=arm,fold=fold,candidate=j['spec']['candidate'],val_smae=value,rank=rank+1))
                if rank<2:
                    for seed in range(5):tasks.append(init_spec(arm,make_job('PP-Former',fold,j['spec'],seed)))
    pd.DataFrame(ranking).to_csv(HERE/'ablation_tuning_ranking.csv',index=False)
    dump(HERE/'ablation_shortlists.json',dict(created=now(),tasks=tasks))
    return tasks

def lock_ensembles(tasks,pooled=False):
    selections=[];scored=[];eval_tasks=[]
    arms=sorted({t['arm'] for t in tasks})
    for arm in arms:
        arm_tasks=[t for t in tasks if t['arm']==arm]
        models=sorted({t['job']['model'] for t in arm_tasks})
        for model in models:
            local={}
            for fold in FOLDS:
                group=[t for t in arm_tasks if t['job']['model']==model and t['job']['fold']==fold]
                cs=sorted({t['job']['spec']['candidate'] for t in group})
                assert len(cs)==2
                options=[(c,[t for t in group if t['job']['spec']['candidate']==c]) for c in cs]+[('equal_top2',group)]
                local[fold]=[]
                for name,ts in options:
                    paths=[HERE/'arms'/arm/'jobs'/t['job']['id']/'validation.csv' for t in ts]
                    v=score(ensemble(paths))
                    local[fold].append((v,name,ts))
            if pooled:
                names=[v[1] for v in local[FOLDS[0]]]
                scores=[(float(np.mean([next(v[0] for v in local[f] if v[1]==n) for f in FOLDS])),n) for n in names]
                best_name=min(scores,key=lambda x:(x[0],10 if x[1]=='equal_top2' else 5,x[1]))[1]
            for fold in FOLDS:
                options=local[fold]
                chosen=next(v for v in options if v[1]==best_name) if pooled else min(options,key=lambda x:(x[0],len(x[2]),x[1]))
                for v,n,ts in options:scored.append(dict(arm=arm,model=model,fold=fold,option=n,val_smae=v,selected=n==chosen[1]))
                selections.append(dict(arm=arm,model=model,fold=fold,choice=chosen[1],val_smae=chosen[0],members=[t['job']['id'] for t in chosen[2]]))
                # Retain both finalists for the common-single-setting diagnostic.
                eval_tasks.extend([t for t in arm_tasks if t['job']['model']==model and t['job']['fold']==fold])
        arm_selections=[s for s in selections if s['arm']==arm]
        arm_eval=[t for t in eval_tasks if t['arm']==arm]
        dump(HERE/'arms'/arm/'selection_locked.json',dict(created=now(),selections=arm_selections,
            evaluation_jobs=[t['job']['id'] for t in arm_eval],test_scoring_before_lock=False,
            rule='pooled_two_stage' if pooled else 'fold_local_two_stage'))
    pd.DataFrame(scored).to_csv(HERE/('l3_ensemble_validation.csv' if pooled else 'ablation_ensemble_validation.csv'),index=False)
    return eval_tasks

def main():
    p=argparse.ArgumentParser();p.add_argument('--slots',default='0,1');p.add_argument('--setup-only',action='store_true')
    a=p.parse_args();setup()
    if a.setup_only:return
    with (HERE/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        slots=list(map(int,a.slots.split(',')))
        tuning=[init_spec(arm,make_job('PP-Former',f,c,0)) for c in candidates('PP-Former') for f in FOLDS for arm in VARIANTS]
        l2=[];sel=[]
        for s in js(SOURCE/'selection_locked.json')['selections']:
            if s['model'] not in MODELS:continue
            sel.append(s)
            for jid in s['members']:l2.append(init_spec('l2_p0',original_job(jid)))
        dump(HERE/'arms/l2_p0/selection_locked.json',dict(created=now(),selections=sel,evaluation_jobs=[t['job']['id'] for t in l2],
            rule='reuse_P1b_final_recipe_no_P0_reselection',test_scoring_before_lock=False))
        pooled=pooled_shortlist()
        smoke=[init_spec(arm,make_job('PP-Former','F2',candidates('PP-Former')[4],0)) for arm in VARIANTS]
        smoke += [init_spec('l2_p0',make_job(m,'F2',candidates(m)[4],0)) for m in MODELS]
        queue(smoke,'smoke',slots,smoke=True)
        reproduction=init_spec('reference',original_job('PP-Former_F2_c4_s0'))
        queue([reproduction],'reference_reproduction',slots)
        new=pd.read_csv(HERE/'arms/reference/jobs/PP-Former_F2_c4_s0/validation.csv')
        old=pd.read_csv(SOURCE/'jobs/PP-Former_F2_c4_s0/validation.csv')
        pd.testing.assert_frame_equal(new[KEY],old[KEY])
        # Retraining need not be bit-reproducible under the original CUDA setup.
        # Preserve the failed numerical check; do not relabel it as a pass.
        import torch
        oldck=torch.load(SOURCE/'jobs/PP-Former_F2_c4_s0/model.pt',map_location='cpu',weights_only=False)
        newck=torch.load(HERE/'arms/reference/jobs/PP-Former_F2_c4_s0/model.pt',map_location='cpu',weights_only=False)
        assert oldck['job']==newck['job'] and oldck['config']==newck['config'] and oldck['modelconfig']==newck['modelconfig']
        for name,value in oldck['scaler'].items():
            if isinstance(value,np.ndarray):np.testing.assert_array_equal(value,newck['scaler'][name])
            else:assert value==newck['scaler'][name]
        pd.testing.assert_frame_equal(pd.read_csv(SOURCE/'jobs/PP-Former_F2_c4_s0/source_split_audit.csv'),
             pd.read_csv(HERE/'arms/reference/jobs/PP-Former_F2_c4_s0/source_split_audit.csv'))
        assert js(HERE/'summary/token_checks.json')['passed'], 'Final checkpoint inference must reproduce before proceeding'
        exact=bool(np.allclose(new.y_pred,old.y_pred,rtol=0,atol=1e-3))
        dump(HERE/'reference_reproduction.json',dict(exact_training_reproduction_passed=exact,
            max_abs=float(np.max(abs(new.y_pred-old.y_pred))),same_job_config_modelconfig_scaler_and_source_split=True,
            old_validation_smae=score(old),new_validation_smae=score(new),
            final_checkpoint_inference_reproduced=True,completed=now(),
            limitation='Original training is not configured for deterministic CUDA execution; numerical cause not isolated. Original baseline is retained, not replaced by this retrain.'))
        queue(pooled,'l3_missing_seeds',slots)
        pooled_eval=lock_ensembles(pooled,pooled=True)
        queue(pooled_eval,'l3_evaluation',slots,evaluate=True)
        queue(tuning+l2,'ablation_tuning_and_l2',slots)
        finalists=ablation_shortlist(tuning)
        queue(finalists,'ablation_replicates',slots)
        final_eval=lock_ensembles(finalists)
        queue(l2+final_eval,'final_evaluation',slots,evaluate=True)
        dump(HERE/'status.json',dict(state='training_and_evaluation_complete',updated=now(),report_pending=True))
        print('TRAINING AND EVALUATION COMPLETE',flush=True)

if __name__=='__main__':main()
