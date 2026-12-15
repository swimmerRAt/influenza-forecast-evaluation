"""Use the frozen VIII training engine with explicitly scoped interventions."""
import argparse
import ast
import sys
from pathlib import Path
from common import HERE, SOURCE, js, sha

sys.path.insert(0,str(SOURCE))
import run_job as B
import models as M
import numpy as np
import torch

BASE_PREPARE=B.prepare
BASE_BUILD=B.build
BASE_CONFIG=B.T.TrainConfig
BASE_FD=B.T.FoldData
BASE_PEAK=M.peak_features
VARIANT='reference'

def configure(arm):
    global VARIANT
    VARIANT=arm
    B.ROOT=HERE/'arms'/arm
    B.D.PANEL=SOURCE/'inputs/kr_weekly_panel.csv'
    B.check_snapshot=check_snapshot
    B.prepare=prepare
    B.build=build
    if arm=='l2_p0':
        class P0Config(BASE_CONFIG):
            def __init__(self,**kw):
                kw['protocol']='P0_hindcast';super().__init__(**kw)
        class FixedEligibility(BASE_FD):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                self.max_lag=1  # Identical train/val/cal/test eligibility to P1b.
        B.T.TrainConfig=P0Config
        B.T.FoldData=FixedEligibility
        def source_windows(d,cfg,Y):
            tree=ast.parse((SOURCE/'source/source_windows.py').read_text())
            node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='clean_windows')
            source=ast.unparse(node)
            old='history = 11 + max(cfg.lag_map.values(), default=0)'
            assert source.count(old)==1
            source=source.replace(old,'history = 12')
            scope={'np':np,'T':B.T};exec(compile(source,'matched_source_windows','exec'),scope)
            return scope['clean_windows'](d,cfg,Y)
        B.source_windows=source_windows
    if arm in ('random','level','nopeak'):
        M.peak_features=peak_features

def check_snapshot():
    manifest=js(HERE/'manifest.json')
    for path,value in manifest['hashes'].items():
        if sha(HERE.parent/path)!=value: raise RuntimeError(f'Frozen input changed: {path}')

def prepare(job,smoke=False):
    values=list(BASE_PREPARE(job,smoke))
    if VARIANT=='nopretrain':
        values[0].pretrain=False
        values[5]=None;values[6]=None
    return tuple(values)

def build(job,cfg,n_groups):
    if VARIANT!='singlescale': return BASE_BUILD(job,cfg,n_groups)
    s=job['spec']
    ab=dict(use_cross_var_attn=False,use_revin=False,dropout=s['dropout'],
            d_model=s['width'],n_layers=s['depth'],use_multiscale_cnn=False)
    model,mc=B.T.build_model(cfg,ab,n_groups,B.T.FEATURES)
    return model,[model.embed,model.mixer,model.encoder],vars(mc)

def selection_scores(x,delta_idx,variant):
    if variant=='level':return x[:,:,:,0].mean(2)
    if variant!='random':return x[:,:,:,delta_idx].mean(2)
    flat=torch.round(x.detach().reshape(len(x),-1)*10000).to(torch.int64)
    pos=torch.arange(1,flat.shape[1]+1,device=x.device,dtype=torch.int64)
    base=(flat*(pos*2654435761)).sum(1)+20261205*374761393
    h=(base[:,None]+torch.arange(x.shape[1],device=x.device)[None,:]*668265263)&0xffffffff
    h=((h^(h>>16))*2246822519)&0xffffffff
    h=((h^(h>>13))*3266489917)&0xffffffff
    return (h^(h>>16)).to(torch.float64)

def peak_features(z,x_patches,delta_idx,top_k=2,mode='softmax',recent_patches=0,min_separation=0):
    if VARIANT=='nopeak':return torch.zeros_like(z[:,0])
    assert recent_patches==0 and min_separation==0
    scores=selection_scores(x_patches,delta_idx,VARIANT)
    k=min(top_k,z.shape[1]);idx=scores.topk(k,dim=1).indices
    selected=torch.gather(z,1,idx.unsqueeze(-1).expand(-1,-1,z.shape[2]))
    if mode=='top1':return selected[:,0]
    if mode=='equal':return selected.mean(1)
    weights=torch.softmax(torch.arange(k,device=z.device,dtype=z.dtype).flip(0),0)
    return (selected*weights[None,:,None]).sum(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--job-file',required=True)
    p.add_argument('--evaluate',action='store_true');p.add_argument('--smoke',action='store_true')
    args=p.parse_args();configure(args.arm);job=js(args.job_file)
    if args.evaluate:B.evaluate(job)
    else:B.run(job,args.smoke)
