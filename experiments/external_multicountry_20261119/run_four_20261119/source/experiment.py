"""Additional retrospective diagnostics; never updates frozen final checkpoints."""
import os
os.environ.pop('INFLU_SAVE_F5', None)
import sys, json, copy, time, hashlib, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'rerun_1011/src'))
import train as T
from improve_stage2 import VARIANTS
from loss_zoo import conditions
from splits import make_folds
OUT=ROOT/'validation_1110/results'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean_windows(d,cfg,Ytr):
    """Per-system chronological 85/15 split; 12-week feature-history purge.

    Source affine maps and imputation fitted on pre-boundary rows only.
    No same-system raw observation supports both retained train/validation windows.
    Related systems may share provenance: this is NOT source-family isolation.
    """
    parts=[[],[]]; audit=[]
    k10,k90=np.quantile(Ytr,[.1,.9]); ymax=np.max(Ytr)
    L,H=cfg.seq_len,cfg.pred_len
    history=11+max(cfg.lag_map.values(),default=0)
    for country,g in d.groupby('country'):
        g=g.sort_values('date').reset_index(drop=True).copy()
        n=len(g); cut=int(n*.85)
        valid=g.valid.to_numpy(bool)&np.isfinite(g.ili)
        fit=g.iloc[:cut].loc[valid[:cut],'ili']
        if len(fit)<L+H+history: continue
        q10,q90=np.quantile(fit,[.1,.9])
        if q90-q10>1e-6:
            a=(k90-k10)/(q90-q10); b=k10-a*q10
            for c in ['ili','ili_lag1','ili_lag2','ili_lag3']:
                g[c]=np.clip(a*g[c]+b,0,None)
            g['ili']=g.ili.clip(upper=1.2*ymax); g['delta_ili']=g.ili.diff()
        X=g.reindex(columns=T.FEATURES).to_numpy(float); y=g.ili.to_numpy(float)
        for c,k in cfg.lag_map.items():
            j=T.FEATURES.index(c); X[k:,j]=X[:-k,j].copy(); X[:k,j]=np.nan
        med=np.nanmedian(X[:cut][valid[:cut]],axis=0); med=np.nan_to_num(med)
        dates=g.date.to_numpy(); ids=[[],[]]
        for t in range(L-1+history,n-H):
            start=t-L+1-history; end=t+H
            if not valid[start:end+1].all(): continue
            if not (np.diff(dates[start:end+1])==np.timedelta64(7,'D')).all(): continue
            side=0 if end<cut else (1 if start>=cut else -1)
            if side<0: continue
            xx=X[t-L+1:t+1].copy(); xx=np.where(np.isfinite(xx),xx,med)
            parts[side].append((xx,y[t+1:t+H+1].copy()))
            ids[side].append((start,end))
        if ids[0] and ids[1]: assert max(e for s,e in ids[0]) < min(s for s,e in ids[1])
        audit.append(dict(country=country,split_date=str(g.date.iloc[cut].date()),
                          n_train=len(ids[0]),n_val=len(ids[1]),raw_dependency_overlap=0,
                          train_dependency_end=str(g.date.iloc[max(e for s,e in ids[0])].date()) if ids[0] else None,
                          val_dependency_start=str(g.date.iloc[min(s for s,e in ids[1])].date()) if ids[1] else None))
    if not all(parts): raise ValueError('Empty clean split')
    return [(np.stack([p[0] for p in z]),np.stack([p[1] for p in z])) for z in parts],audit

def config():
    return T.TrainConfig(anchor=True,protocol='P1b_realtime',nested_folds=True,**dict(conditions())['C_pinball75'])

def run(fold,seed,arm,smoke=False):
    out=OUT/('smoke' if smoke else 'full');out.mkdir(parents=True,exist_ok=True)
    stem=f'{fold.fold_id}_s{seed}_{arm}'; dest=out/f'{stem}.csv'
    if dest.exists(): return
    torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed)
    cfg=config()
    if smoke: cfg.epochs=2;cfg.pretrain_epochs=2;cfg.freeze_epochs=1;cfg.patience=2
    ab=dict(VARIANTS['cj_A1'][1]);ab['use_revin']=False
    fds=[(i,T.FoldData(fold,a,seq_len=cfg.seq_len,lag_map=cfg.lag_map)) for i,a in enumerate(T.AGE_GROUPS)]
    X,Y,A=T.collect(fds,'train');Xv,Yv,Av=T.collect(fds,'val')
    sc=T.Scaler(X,Y,A,7,False,True,T.FEATURES)
    # Both treatments use IDENTICAL input and target affine statistics.
    if arm=='noanchor': sc.anchor=False
    model,mc=T.build_model(cfg,ab,7,T.FEATURES)
    start=time.time(); phases=[]
    d=pd.read_csv(T.BASE/'data/panel/pretrain_big.csv',parse_dates=['date'])
    cutoff=fds[0][1].df.loc[fds[0][1].te_idx[0],'date'];d=d[d.date<cutoff]
    if arm=='blocked':
        ((Xp,Yp),(Xq,Yq)),audit=clean_windows(d,cfg,Y)
        pd.DataFrame(audit).to_csv(out/f'{stem}_split.csv',index=False)
        sp=T.Scaler(Xp,Yp,np.zeros(len(Xp),int),1,False,True,T.FEATURES)
    else:
        Xall,Yall=T._pw(T._rescale_to_fold(d,Y),cfg)
        sp=T.Scaler(Xall,Yall,np.zeros(len(Xall),int),1,False,True,T.FEATURES)
        perm=np.random.default_rng(seed).permutation(len(Xall));cut=int(.85*len(perm))
        Xp,Yp=Xall[perm[:cut]],Yall[perm[:cut]];Xq,Yq=Xall[perm[cut:]],Yall[perm[cut:]]
    # Anchoring changes in BOTH pretraining and fine-tuning; statistics stay fixed.
    if arm=='noanchor': sp.anchor=False
    hi=np.array([np.quantile(Yp,cfg.peak_area_threshold)]);lo=np.array([np.quantile(Yp,.5)])
    lp=T.to_loader(Xp,Yp,np.zeros(len(Xp),int),sp,cfg,True,hi,lo)
    lq=T.to_loader(Xq,Yq,np.zeros(len(Xq),int),sp,cfg,False,hi,lo)
    print(stem,'pretrain',len(Xp),len(Xq),flush=True)
    v=T.run_epochs(model,lp,lq,mc,cfg,cfg.pretrain_epochs,cfg.pretrain_lr,25,verbose=True)
    phases.append(dict(phase='pretrain',val_mae_normalized=v,elapsed=time.time()-start))
    print(stem,'pretrain done',round(time.time()-start),flush=True)
    hi=np.array([np.quantile(Y[A==a],cfg.peak_area_threshold) for a in range(7)])
    lo=np.array([np.quantile(Y[A==a],.5) for a in range(7)])
    lt=T.to_loader(X,Y,A,sc,cfg,True,hi,lo);lv=T.to_loader(Xv,Yv,Av,sc,cfg,False,hi,lo)
    bb=[model.cross_var,model.embed,model.mixer,model.encoder]
    for m in bb:
        if m is not None:
            for p in m.parameters():p.requires_grad=False
    T.run_epochs(model,lt,lv,mc,cfg,cfg.freeze_epochs,cfg.lr,cfg.freeze_epochs)
    for m in bb:
        if m is not None:
            for p in m.parameters():p.requires_grad=True
    groups=[{'params':[p for m in bb if m is not None for p in m.parameters()],'lr_mult':cfg.backbone_lr_mult},
            {'params':[p for n,p in model.named_parameters() if not any(n.startswith(k) for k in ['cross_var','embed','mixer','encoder'])],'lr_mult':1.}]
    v=T.run_epochs(model,lt,lv,mc,cfg,cfg.epochs,cfg.lr,cfg.patience,groups,verbose=True)
    phases.append(dict(phase='finetune',val_mae_normalized=v,elapsed=time.time()-start))
    model.eval(); rows=[]
    for split in ['val','cal','test']:
        for ai,fd in fds:
            for h in range(1,5):
                t,tau=fd.test_targets(h,split)
                if not len(t):continue
                xx=fd.window_at(t);aa=np.full(len(t),ai,int)
                with torch.no_grad():
                    pp=model(T.patchify(torch.tensor(sc.tx(xx,aa),dtype=torch.float32,device=T.DEVICE),cfg.patch_len,cfg.stride),torch.tensor(aa,device=T.DEVICE)).cpu().numpy()
                yy=np.clip(sc.inv_y(pp,aa,xx)[:,h-1],0,cfg.clip_mult*np.nanmax(fd.y_train))
                rows.extend(dict(arm=arm,fold=fold.fold_id,seed=seed,split=split,age_group=fd.age,horizon=h,date=str(pd.Timestamp(fd.dates[j]).date()),y_true=float(fd.y[j]),y_pred=float(p),sd=float(np.std(fd.y_train))) for j,p in zip(tau,yy))
    torch.save(dict(state=model.state_dict(),scaler=sc,config=vars(cfg),ablation=ab),out/f'{stem}.pt')
    pd.DataFrame(rows).to_csv(dest,index=False)
    (out/f'{stem}.json').write_text(json.dumps(dict(arm=arm,seed=seed,fold=fold.fold_id,config=vars(cfg),phases=phases,seconds=time.time()-start,source_hash=sha(__file__),scope='A1 single variant; retrospective; not independent E4 validation'),indent=2))
    print('DONE',stem,round(time.time()-start),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folds',default='F5');p.add_argument('--seeds',default='0');p.add_argument('--arms',default='reference,noanchor,blocked');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    for seed in map(int,a.seeds.split(',')):
        for fold in make_folds(nested=True):
            if fold.fold_id in a.folds.split(','):
                for arm in a.arms.split(','):
                    if arm not in ['reference','noanchor','blocked']:raise ValueError(arm)
                    run(fold,seed,arm,a.smoke)
