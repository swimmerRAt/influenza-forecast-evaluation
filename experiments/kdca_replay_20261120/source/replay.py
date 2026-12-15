"""Fixed-model, common-cohort replay of archived KDCA ILI releases."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
OLD=PROJECT/'availability_1111/run_20261111'
os.environ['PP_VALIDATION_PROJECT_ROOT']=str(PROJECT)
os.environ.setdefault('MPLCONFIGDIR','/tmp/kdca-replay-mpl')
sys.path[:0]=[str(PROJECT/'availability_1111/vendor'),str(OLD/'source')]
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
import torch
import train as T
import models as M
from dl_baselines import DLinear
from availability_data import AvailabilityFold,set_panel,WEATHER
from splits import make_folds
from data_prep import days_since_peak
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

OUT=ROOT/'results'
ARMS=['A','B','C','D','C_same','D_same']
KEY=['age_group','horizon','date','origin']
FEATURES=list(T.FEATURES)
ILI=['ili','delta_ili','days_since_peak','ili_lag1','ili_lag2','ili_lag3']
ORIGINS=pd.date_range('2024-10-28','2025-04-07',freq='W-MON')
CHECKS={}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def derive(y):
    d=pd.DataFrame({'ili':y})
    d['delta_ili']=d.ili.diff()
    d['days_since_peak']=days_since_peak(np.asarray(y))
    for lag in (1,2,3):d[f'ili_lag{lag}']=d.ili.shift(lag)
    return d

def construct(panel=None,vintage=None,write=True):
    set_panel(panel or OLD/'inputs/kr_weekly_panel.csv')
    fold=next(f for f in make_folds(nested=True) if f.fold_id=='F4')
    vint=pd.read_csv(OUT/'ili_vintages.csv',parse_dates=['date','posted_date']) if vintage is None else vintage
    vintage_rows=[];audit=[];chunks=[];meta=[];fds=[]
    for ai,age in enumerate(T.AGE_GROUPS):
        fd=AvailabilityFold(fold,age,'A1');fb=AvailabilityFold(fold,age,'B1')
        fds.append((ai,fd))
        inds=np.array([np.where(fd.dates==t.to_datetime64())[0][0] for t in ORIGINS])
        for h in range(1,5):
            tt,jj=fd.test_targets(h)
            assert set(inds)<=set(tt),('cohort missing',age,h)
        base=fd.window_at(inds)
        weather=base.copy()
        raw_b=fb.raw_window_at(inds)
        for col in WEATHER:
            c=FEATURES.index(col)
            weather[:,:,c]=np.where(np.isfinite(raw_b[:,:,c]),raw_b[:,:,c],fd.feat_median[c])
        # Verify our causal ILI derivation exactly matches the archived pipeline.
        derived=derive(fd.y)
        for c in ILI:
            ix=FEATURES.index(c)
            z=derived[c].to_numpy()[inds[:,None]-np.arange(16,0,-1)[None,:]]
            assert np.allclose(z,base[:,:,ix],atol=1e-10,equal_nan=True),c
        all_x={'A':base,'B':weather}
        va=vint[vint.age_group==age].sort_values(['posted_date','issue'])
        for same in (False,True):
            arms=('C_same','D_same') if same else ('C','D')
            xx={arm:weather.copy() for arm in arms}
            for k,(t,origin) in enumerate(zip(inds,ORIGINS)):
                issue_day=origin+pd.Timedelta(days=3)
                eligible=va[va.posted_date.le(issue_day) if same else va.posted_date.lt(issue_day)]
                latest=eligible.drop_duplicates('date',keep='last').set_index('date')
                # Never use an observation later than the preceding surveillance week.
                latest=latest[latest.index<=origin-pd.Timedelta(weeks=1)]
                cutoff=pd.Timestamp(latest.index.max())
                need=pd.DatetimeIndex(fd.dates[t-27:t])
                past=need[need<=cutoff]
                assert set(past)<=set(latest.index),('missing archive history',age,origin,set(past)-set(latest.index))
                assert len(past)>0
                same_count=int((va.posted_date==issue_day).sum())
                audit.append(dict(age_group=age,origin=str(origin.date()),issue_at=f'{issue_day.date()}T18:00:00+09:00',
                    boundary='include_same_day' if same else 'prior_dates_only',latest_ili_label=str(cutoff.date()),
                    lag_weeks=int((origin-cutoff).days//7),same_day_records=same_count,
                    bulletin_date=str(latest.loc[cutoff,'posted_date'].date()),
                    weather_last_day=str((origin-pd.Timedelta(days=1)).date())))
                for arm in arms:
                    vals=pd.Series(np.nan,index=pd.DatetimeIndex(fd.dates))
                    present=vals.index.intersection(latest.index)
                    if arm.startswith('C'):
                        vals.loc[present]=pd.Series(fd.y,index=vals.index).loc[present]
                    else:
                        vals.loc[present]=latest.loc[present,'ili']
                    vals=vals.ffill()
                    dy=derive(vals.to_numpy())
                    source_ix=np.arange(t-16,t)
                    for col in ILI:xx[arm][k,:,FEATURES.index(col)]=dy[col].to_numpy()[source_ix]
                    assert np.isfinite(xx[arm][k]).all()
                # Audit every raw ILI dependency of the as-of-vintage tensor.
                for obs in past:
                    v=latest.loc[obs]
                    vintage_rows.append(dict(age_group=age,origin=str(origin.date()),boundary='same' if same else 'strict',
                        observation_date=str(obs.date()),issue=v['issue'],posted_date=str(v.posted_date.date()),
                        ili=float(v.ili),pdf_url=v.pdf_url))
            all_x.update(xx)
        for arm in ARMS:
            chunks.append(all_x[arm])
            for t,origin in zip(inds,ORIGINS):
                meta.append(dict(age_index=ai,age_group=age,arm=arm,origin=str(origin.date()),
                    t=int(t),sd=float(np.std(fd.y_train))+1e-8,clip_max=float(np.max(fd.y_train))))
    x=np.concatenate(chunks)
    md=pd.DataFrame(meta)
    assert len(md)==len(x)==7*6*24
    if write:
        pd.DataFrame(audit).to_csv(OUT/'origin_availability.csv',index=False)
        pd.DataFrame(vintage_rows).to_csv(OUT/'input_release_provenance.csv',index=False)
        np.savez_compressed(OUT/'input_tensors.npz',X=x,age=md.age_index.to_numpy())
        md.to_csv(OUT/'input_tensor_keys.csv',index=False)
    CHECKS['archived_dependency_coverage']=True
    CHECKS['original_ili_feature_reconstruction']=True
    CHECKS['common_origins']=len(ORIGINS)
    CHECKS['tensor_shape']=list(x.shape)
    return fds,x,md

def long_rows(pred,md,fds,model,variant=None,seed=None):
    rows=[]
    for i,r in enumerate(md.itertuples(index=False)):
        fd=fds[r.age_index][1]
        for h in range(1,5):
            j=r.t+h
            rows.append(dict(arm=r.arm,model=model,age_group=r.age_group,origin=r.origin,
                horizon=h,date=str(pd.Timestamp(fd.dates[j]).date()),y_true=float(fd.y[j]),sd=r.sd,
                y_pred=float(pred[i,h-1]),variant=variant,seed=seed))
    return pd.DataFrame(rows)

def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available(),'GPU replay required to match archived FP32 execution'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    fds,x,md=construct()
    ages=md.age_index.to_numpy()
    jobs=[j for j in json.loads((OLD/'manifest.json').read_text())['jobs'] if j['scenario']=='A1' and j['fold']=='F4']
    assert len(jobs)==40
    members=[];replay=[];source=[]
    for ji,j in enumerate(jobs):
        folder=OLD/'jobs'/j['id']
        comp=json.loads((folder/'complete.json').read_text())
        assert sha(folder/'model.pt')==comp['hashes']['model.pt']
        ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
        cfg=T.TrainConfig(**ck['config']);sc=ck['scaler']
        is_pp=j['experiment']=='blocked'
        model=M.PeakAwarePatchTST(ck['model_config']) if is_pp else DLinear(cfg.seq_len,cfg.pred_len,c_in=len(FEATURES))
        model.load_state_dict(ck['state'],strict=True);model.cuda().eval()
        xt=torch.tensor(sc.tx(x,ages),dtype=torch.float32,device='cuda')
        at=torch.tensor(ages,dtype=torch.long,device='cuda')
        yh=[]
        with torch.no_grad():
            for pos in range(0,len(x),128):
                xx=xt[pos:pos+128]
                yy=model(T.patchify(xx,cfg.patch_len,cfg.stride),at[pos:pos+128]) if is_pp else model(xx)
                yh.append(yy.cpu().numpy())
        pred=np.maximum(sc.inv_y(np.concatenate(yh),ages,x),0)
        pred=np.minimum(pred,cfg.clip_mult*md.clip_max.to_numpy()[:,None])
        z=long_rows(pred,md,fds,j['experiment'],j['variant'],j['seed'])
        old=pd.read_csv(folder/'predictions.csv')
        merged=z[z.arm=='A'].merge(old[old.split=='test'],on=KEY,suffixes=('','_old'),validate='one_to_one')
        assert len(merged)==672
        err=float(((merged.y_pred-merged.y_pred_old).abs()/merged.sd).max())
        assert err<1e-4,('replay failed',j,err)
        members.append(z)
        replay.append(dict(model=j['experiment'],job=j['id'],max_sd_scaled_replay_error=err,points=len(merged)))
        source.append(dict(job=j['id'],checkpoint=str(folder/'model.pt'),sha256=comp['hashes']['model.pt']))
        print('REPLAY',ji+1,'/40',j['id'],err,flush=True)
    members=pd.concat(members,ignore_index=True)
    members.to_csv(OUT/'member_predictions.csv',index=False)
    group=['arm','model']+KEY
    assert (members.groupby(group).size()==20).all()
    pred=members.groupby(group,as_index=False).agg(y_pred=('y_pred','mean'),y_true=('y_true','first'),sd=('sd','first'))
    params=json.loads((OLD/'baselines/A1_F4/complete.json').read_text())['best_params']
    gp=np.zeros((len(x),4));pp=np.zeros_like(gp)
    for ai,fd in fds:
        _,tr,y=fd.windows('train')
        anc=tr[:,-1,FEATURES.index('ili')]
        sc=StandardScaler().fit(tr.reshape(len(tr),-1))
        ix=np.where(ages==ai)[0]
        xx=sc.transform(x[ix].reshape(len(ix),-1));a=x[ix,-1,FEATURES.index('ili')]
        for h in range(4):
            model=LGBMRegressor(verbose=-1,random_state=0,n_jobs=1,**params).fit(sc.transform(tr.reshape(len(tr),-1)),y[:,h]-anc)
            gp[ix,h]=np.clip(model.predict(xx)+a,0,None)
            pp[ix,h]=a
    for name,arr in [('gbm',gp),('persistence',pp)]:
        z=long_rows(arr,md,fds,name)
        old=pd.read_csv(OLD/'baselines/A1_F4/predictions.csv')
        merged=z[z.arm=='A'].merge(old[(old.split=='test')&(old.model==name)],on=KEY,suffixes=('','_old'),validate='one_to_one')
        err=float(((merged.y_pred-merged.y_pred_old).abs()/merged.sd).max())
        assert len(merged)==672 and err<1e-7,(name,err)
        replay.append(dict(model=name,job='recreated_train_only' if name=='gbm' else 'anchor',max_sd_scaled_replay_error=err,points=len(merged)))
        pred=pd.concat([pred,z[group+['y_pred','y_true','sd']]],ignore_index=True)
    cal=pd.read_csv(OLD/'summary/calibration.csv')
    cal=cal[(cal.scenario=='A1')&(cal.fold=='F4')&(cal.ensemble=='E4')]
    pred=pred.merge(cal[['model','horizon','k']],on=['model','horizon'],validate='many_to_one')
    pred['pred_cal']=pred.y_pred*pred.k
    for suffix,col in [('raw','y_pred'),('cal','pred_cal')]:
        pred['ae_'+suffix]=(pred[col]-pred.y_true).abs()/pred.sd
        pred['mae_'+suffix]=(pred[col]-pred.y_true).abs()
        pred['bias_'+suffix]=pred[col]-pred.y_true
    assert len(pred)==4*6*672
    assert np.isfinite(pred.select_dtypes('number')).all().all()
    assert (pred.groupby(KEY).y_true.nunique()==1).all()
    assert (pred.groupby(['arm','model']).size()==672).all()
    pred.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(replay).to_csv(OUT/'checkpoint_reproduction.csv',index=False)
    (ROOT/'checkpoint_manifest.json').write_text(json.dumps(source,indent=2))
    CHECKS.update(checkpoint_reproduction=True,complete_20_member_ensembles=True,
        same_targets_and_keys=True,finite_predictions=True,gbm_exact_fit_reproduction=True,
        protocol_sha256=sha(ROOT/'PROTOCOL.md'),panel_sha256=sha(OLD/'inputs/kr_weekly_panel.csv'),
        release_manifest_sha256=sha(ROOT/'release_manifest.json'))
    (OUT/'replay_checks.json').write_text(json.dumps(CHECKS,indent=2))
    print('COMPLETE',len(pred),flush=True)

if __name__=='__main__':main()
