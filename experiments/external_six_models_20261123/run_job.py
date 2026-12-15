"""Train one candidate; tuning never writes calibration/test predictions."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.pop('INFLU_SAVE_F5',None)
sys.path.insert(0,str(ROOT/'dependencies'))
sys.path.insert(0,str(ROOT/'source'))
import numpy as np
import pandas as pd
import torch
import train as T
import dataset as D
import protocol as P
from splits import Fold
from adapters import Official
from plan import MODELS, candidates

FEATURES = ['ili','delta_ili','week_sin','week_cos','days_since_peak','ili_lag1','ili_lag2','ili_lag3']
T.FEATURES = D.FEATURES = P.FEATURES = FEATURES
KEY = ['fold','split','age_group','horizon','date']


class ExternalFoldData(D.FoldData):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.te_idx=np.where(np.isin(self.season,[2024,2025]) & self.valid)[0]

    def _span_ok(self,t):
        start=t-self.L+1-12
        return start>=0 and bool(self.valid[start:t+1].all()) and bool((np.diff(self.dates[start:t+1])==np.timedelta64(7,'D')).all())


def configure_target(code):
    path=ROOT/'inputs'/code/'kr_weekly_panel.csv'
    if D.PANEL != path:
        D.PANEL=path;D._panel_cache=None
    meta=json.loads((ROOT/'inputs'/code/'manifest.json').read_text())
    T.AGE_GROUPS=D.AGE_GROUPS=meta['ages']
    T.FoldData=ExternalFoldData
    T.make_folds=lambda nested=True:[Fold(code,2024,2022,meta['train_seasons'],2023)]
    return meta


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str))
    temp.replace(path)


def check_snapshot():
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name,value in manifest['hashes'].items():
        if sha(ROOT/name)!=value:
            raise RuntimeError(f'Frozen input/source changed: {name}')


def source_windows(d,cfg,Y):
    # Execute only the preserved clean_windows definition; its original
    # module has path-setting side effects that are inappropriate here.
    tree=ast.parse((ROOT/'source/source_windows.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='clean_windows')
    scope={'np':np,'T':T}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_clean_windows','exec'),scope)
    return scope['clean_windows'](d,cfg,Y)


def prepare(job,smoke=False):
    configure_target(job['fold'])
    spec=job['spec']
    cfg=T.TrainConfig(seq_len=16,anchor=spec['anchor'],protocol='P1b_realtime',
                      nested_folds=True,lr=spec['lr'],loss_name=spec['loss'],pinball_q=.75)
    cfg.pretrain=spec['source'] is not None
    if smoke:
        cfg.epochs=2;cfg.pretrain_epochs=2;cfg.freeze_epochs=1;cfg.patience=2
    fold=next(f for f in T.make_folds(nested=True) if f.fold_id==job['fold'])
    fds=[(i,T.FoldData(fold,a,seq_len=16,lag_map=cfg.lag_map)) for i,a in enumerate(T.AGE_GROUPS)]
    X,Y,A=T.collect(fds,'train'); Xv,Yv,Av=T.collect(fds,'val')
    assert len(X)>0 and len(Xv)>0
    n_target=len(T.AGE_GROUPS)
    n_groups=n_target; source=None; audit=[]
    cutoff=None
    if cfg.pretrain:
        # Preserve the stricter common external source cutoff, before tuning.
        cutoff=pd.Timestamp('2022-01-03')
        d=pd.read_csv(ROOT/'inputs'/f'pretrain_{spec["source"]}.csv',parse_dates=['date'])
        from controls import prohibited
        assert d.date.max()<cutoff
        assert not d.country.map(prohibited).any(),'Target country appears in source pretraining'
        ((Xp,Yp),(Xq,Yq)),audit=source_windows(d,cfg,Y)
        source=(Xp,Yp,Xq,Yq)
        if spec['joint']:
            n=min(len(X),len(Xp));ix=np.random.default_rng(job['seed']+991).choice(len(Xp),n,replace=False)
            X=np.concatenate([X,Xp[ix]]);Y=np.concatenate([Y,Yp[ix]])
            A=np.concatenate([A,np.full(n,n_target,dtype=int)]);n_groups=n_target+1
    scaler=T.Scaler(X,Y,A,n_groups,False,cfg.anchor,T.FEATURES)
    sd=np.array([np.std(fd.y_train)+1e-8 for _,fd in fds]+([np.std(Yp)+1e-8] if spec['joint'] else []))
    if source:
        sp=T.Scaler(Xp,Yp,np.zeros(len(Xp),int),1,False,cfg.anchor,T.FEATURES)
    else:
        sp=None
    for array in (X,Y,A,Xv,Yv,Av):
        assert np.isfinite(array).all()
    return cfg,fds,(X,Y,A,Xv,Yv,Av),scaler,sd,source,sp,audit,n_groups,cutoff


def build(job,cfg,n_groups):
    s=job['spec']
    if job['model']=='PP-Former':
        ab=dict(use_cross_var_attn=False,use_revin=False,dropout=s['dropout'],
                d_model=s['width'],n_layers=s['depth'])
        model,mc=T.build_model(cfg,ab,n_groups,T.FEATURES)
        backbone=[m for m in (model.cross_var,model.embed,model.mixer,model.encoder) if m is not None]
        config=vars(mc)
    else:
        model=Official(job['model'],s,n_features=len(FEATURES)).cuda()
        backbone=[]
        config=model.config
    return model,backbone,config


def forward(model,x,a,cfg,is_pp):
    if is_pp:
        return model(T.patchify(x,cfg.patch_len,cfg.stride),a)
    return model(x,a)


def tensors(X,Y,A,sc,sd):
    weights=sc.y_sd[A]/sd[A]
    # Validation scoring reconstructs original-scale predictions, clips with
    # the same rule as export, and averages ages/horizons equally.
    base=sc.y_mu[A,None]+(X[:,-1,0,None] if sc.anchor else 0.)
    vals=(sc.tx(X,A),sc.ty(Y,A,X),A,weights,base,Y)
    return tuple(torch.as_tensor(v,dtype=torch.long if i==2 else torch.float32,device='cuda')
                 for i,v in enumerate(vals))


def objective(p,y,name):
    e=y-p
    if name=='mse':return e.square().mean()
    if name=='mae':return e.abs().mean()
    if name=='pinball':return torch.maximum(.75*e,-.25*e).mean()
    raise ValueError(name)


def fit(model,tr,va,cfg,epochs,lr,patience,is_pp,seed,phase,out,sd,sc,clipmax,groups=None):
    optimizer=torch.optim.AdamW(groups or model.parameters(),lr=lr,weight_decay=cfg.weight_decay)
    rng=torch.Generator().manual_seed(seed)
    start=time.monotonic();best=float('inf');state=None;bad=0;history=[]
    sy=torch.as_tensor(sc.y_sd,dtype=torch.float32,device='cuda')
    den=torch.as_tensor(sd,dtype=torch.float32,device='cuda')
    upper=torch.as_tensor(clipmax,dtype=torch.float32,device='cuda')

    def score():
        model.eval();errors=[];ages=[]
        with torch.no_grad():
            for i in range(0,len(va[0]),128):
                x,y,a,w,base,raw=(v[i:i+128] for v in va)
                p=forward(model,x,a,cfg,is_pp)*sy[a,None]+base
                p=torch.minimum(p.clamp_min(0),upper[a,None])
                errors.append((p-raw).abs()/den[a,None]);ages.append(a)
        e=torch.cat(errors);a=torch.cat(ages)
        return float(torch.stack([e[a==k].mean() for k in a.unique()]).mean())

    # Retain the incoming checkpoint if fine-tuning/adaptation makes it worse.
    initial=score()
    if phase!='pretrain' and math.isfinite(initial):
        best=initial;state=copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        ramp=min(1.,(epoch+1)/max(1,cfg.warmup))
        rate=lr*ramp*(.5*(1+math.cos(math.pi*epoch/epochs)) if epoch>=cfg.warmup else 1.)
        for g in optimizer.param_groups:g['lr']=rate*g.get('lr_mult',1.)
        model.train();order=torch.randperm(len(tr[0]),generator=rng).to('cuda')
        for ix in order.split(cfg.batch_size):
            x,y,a=tuple(v[ix] for v in tr[:3])
            optimizer.zero_grad(set_to_none=True)
            loss=objective(forward(model,x,a,cfg,is_pp),y,cfg.loss_name)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss {phase}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        value=score()
        if not math.isfinite(value):raise FloatingPointError('Nonfinite validation sMAE')
        if value<best-1e-6:best=value;state=copy.deepcopy(model.state_dict());bad=0
        else:bad+=1
        history.append(dict(epoch=epoch+1,val_smae=value))
        atomic(out/'progress.json',dict(phase=phase,epoch=epoch+1,max_epochs=epochs,
                                      best_val_smae=best,seconds=time.monotonic()-start))
        if epoch%10==0 or bad>=patience:
            print(f'{phase} {epoch+1}/{epochs} val={value:.6f} best={best:.6f} sec={time.monotonic()-start:.1f}',flush=True)
        if bad>=patience:break
    if state is None:raise ValueError('No finite checkpoint')
    model.load_state_dict(state)
    atomic(out/f'{phase}_history.json',history)
    return dict(phase=phase,epochs=epoch+1,best_val_smae=best,initial_val_smae=initial,seconds=time.monotonic()-start)


def predictions(model,fds,sc,cfg,is_pp,splits):
    model.eval();rows=[]
    for split in splits:
        for ai,fd in fds:
            for h in range(1,5):
                origins,targets=fd.test_targets(h,split)
                if not len(origins):continue
                xx=fd.window_at(origins);aa=np.full(len(xx),ai,int);ys=[]
                with torch.no_grad():
                    for i in range(0,len(xx),128):
                        xt=torch.as_tensor(sc.tx(xx[i:i+128],aa[i:i+128]),dtype=torch.float32,device='cuda')
                        at=torch.as_tensor(aa[i:i+128],dtype=torch.long,device='cuda')
                        ys.append(forward(model,xt,at,cfg,is_pp).cpu().numpy())
                pp=np.clip(sc.inv_y(np.concatenate(ys),aa,xx)[:,h-1],0,2*np.max(fd.y_train))
                rows.extend(dict(fold=fd.fold.fold_id,split=split,age_group=fd.age,horizon=h,
                                 season=int(fd.season[j]),
                                 date=str(pd.Timestamp(fd.dates[j]).date()),
                                 origin=str(pd.Timestamp(fd.dates[o]).date()),y_true=float(fd.y[j]),
                                 y_pred=float(p),sd=float(np.std(fd.y_train))+1e-8,
                                 high_threshold=float(fd.high_threshold))
                            for o,j,p in zip(origins,targets,pp))
    d=pd.DataFrame(rows)
    assert not d.duplicated(KEY).any()
    assert np.isfinite(d[['y_true','y_pred','sd']].to_numpy()).all()
    return d


def run(job,smoke=False):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback disabled')
    if not smoke:check_snapshot()
    out=ROOT/('smoke' if smoke else 'jobs')/job['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    start=time.monotonic();seed=job['seed'];torch.manual_seed(seed);np.random.seed(seed)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    cfg,fds,arrays,sc,sd,src,sp,audit,n_groups,cutoff=prepare(job,smoke)
    X,Y,A,Xv,Yv,Av=arrays
    model,backbone,modelconfig=build(job,cfg,n_groups);is_pp=job['model']=='PP-Former'
    train=tensors(X,Y,A,sc,sd);valid=tensors(Xv,Yv,Av,sc,sd)
    upper=np.array([2*np.max(fd.y_train) for _,fd in fds]+([2*np.max(Y)] if job['spec']['joint'] else []))
    phases=[]
    print('START',job,'windows',len(X),len(Xv),'source',None if src is None else (len(src[0]),len(src[2])),flush=True)
    if src:
        Xp,Yp,Xq,Yq=src;sdsrc=np.array([np.std(Yp)+1e-8])
        ptr=tensors(Xp,Yp,np.zeros(len(Xp),int),sp,sdsrc)
        pva=tensors(Xq,Yq,np.zeros(len(Xq),int),sp,sdsrc)
        phases.append(fit(model,ptr,pva,cfg,cfg.pretrain_epochs,cfg.pretrain_lr,25,is_pp,
                          seed+1000,'pretrain',out,sdsrc,sp,np.array([2*np.max(Yp)])))
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},out/'pretrained.pt')
        pd.DataFrame(audit).to_csv(out/'source_split_audit.csv',index=False)
        del ptr,pva
    if backbone and src:
        for m in backbone:
            for p in m.parameters():p.requires_grad=False
        phases.append(fit(model,train,valid,cfg,cfg.freeze_epochs,cfg.lr,cfg.freeze_epochs,
                          is_pp,seed+2000,'adapt',out,sd,sc,upper))
        for m in backbone:
            for p in m.parameters():p.requires_grad=True
    groups=None
    if backbone and src:
        ids={id(p) for m in backbone for p in m.parameters()}
        groups=[dict(params=[p for p in model.parameters() if id(p) in ids],lr_mult=.1),
                dict(params=[p for p in model.parameters() if id(p) not in ids],lr_mult=1.)]
    phases.append(fit(model,train,valid,cfg,cfg.epochs,cfg.lr,cfg.patience,is_pp,
                      seed+3000,'finetune',out,sd,sc,upper,groups))
    pred=predictions(model,fds,sc,cfg,is_pp,['val'])
    pred.to_csv(out/'validation.csv',index=False)
    score=pred.assign(ae=(pred.y_pred-pred.y_true).abs()/pred.sd).groupby(['age_group','horizon']).ae.mean().mean()
    torch.save(dict(state={k:v.cpu() for k,v in model.state_dict().items()},scaler=vars(sc),
                    config=vars(cfg),modelconfig=modelconfig,job=job,n_groups=n_groups),out/'model.pt')
    atomic(out/'complete.json',dict(job=job,smoke=smoke,val_smae=float(score),phases=phases,
        seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()),
        source_cutoff=cutoff,peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,
        config=vars(cfg),modelconfig=modelconfig,torch=torch.__version__,
        hashes={p:sha(out/p) for p in ['model.pt','validation.csv']},
        scope='Retrospective model development; no calibration/test scores used for selection.'))
    print('COMPLETE',job['id'],'validation_sMAE',score,flush=True)


def evaluate(job):
    check_snapshot()
    lock=json.loads((ROOT/'selection_locked.json').read_text())
    if job['id'] not in lock['evaluation_jobs']:raise ValueError('Job not selected before evaluation')
    out=ROOT/'jobs'/job['id']
    if (out/'evaluation_complete.json').exists():return
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    meta=json.loads((out/'complete.json').read_text())
    for name,value in meta['hashes'].items():
        if sha(out/name)!=value:raise RuntimeError(f'Checkpoint artifact changed: {out/name}')
    saved=torch.load(out/'model.pt',map_location='cpu',weights_only=False)
    cfg,fds,_,_,_,_,_,_,n_groups,_=prepare(job)
    sc=T.Scaler.__new__(T.Scaler);sc.__dict__.update(saved['scaler'])
    model,_,_=build(job,cfg,n_groups);model.load_state_dict(saved['state'])
    d=predictions(model,fds,sc,cfg,job['model']=='PP-Former',['val','cal','test'])
    d.to_csv(out/'predictions.csv',index=False)
    atomic(out/'evaluation_complete.json',dict(rows=len(d),sha256=sha(out/'predictions.csv')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--model',choices=MODELS)
    p.add_argument('--candidate',default='c0');p.add_argument('--fold',default='TW')
    p.add_argument('--smoke',action='store_true');p.add_argument('--evaluate',action='store_true')
    args=p.parse_args()
    if args.job:
        job=json.loads(args.job)
    else:
        from plan import job as make_job
        spec=next(c for c in candidates(args.model) if c['candidate']==args.candidate)
        job=make_job(args.model,args.fold,spec,0)
    evaluate(job) if args.evaluate else run(job,args.smoke)
