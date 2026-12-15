"""Train one availability condition with the audited matched GPU trainer."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import gpu_suite as G
from availability_data import AvailabilityFold, features_for, set_panel

SCENARIO = None


def prepare(fold, variant, seed, experiment, cfg):
    T = G.T
    panel = 'kr_weekly_panel_legacy.csv' if SCENARIO == 'L1' else 'kr_weekly_panel.csv'
    set_panel(G.INPUT_DIR/panel)
    fds = [(i, AvailabilityFold(fold, age, SCENARIO, cfg.seq_len)) for i, age in enumerate(T.AGE_GROUPS)]
    X, Y, A = T.collect(fds, 'train')
    Xv, Yv, Av = T.collect(fds, 'val')
    cache = G.INPUT_DIR/f'external_{fold.fold_id}_{"big" if variant in (1,3) else "bignh"}_{"dry" if SCENARIO[0]=="D" else "full"}.npz'
    with np.load(cache) as z:
        Xp,Yp,Xq,Yq = [z[name].copy() for name in ('Xp','Yp','Xq','Yq')]
    audit = json.loads(cache.with_suffix('.json').read_text())
    n_groups = len(T.AGE_GROUPS)
    if variant in (3,4):
        n = min(len(Xp),len(X))
        ix = np.random.default_rng(seed+991).choice(len(Xp),n,replace=False)
        X = np.concatenate([X,Xp[ix]])
        Y = np.concatenate([Y,Yp[ix]])
        A = np.concatenate([A,np.full(n,n_groups,dtype=int)])
        n_groups += 1
    sc = T.Scaler(X,Y,A,n_groups,False,True,T.FEATURES)
    sp = T.Scaler(Xp,Yp,np.zeros(len(Xp),dtype=int),1,False,True,T.FEATURES)
    arrays = (X,Y,A,Xv,Yv,Av,Xp,Yp,Xq,Yq)
    assert all(np.isfinite(v).all() for v in arrays)
    return fds,arrays,sc,sp,audit,n_groups


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',required=True); p.add_argument('--job',required=True)
    p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    manifest=json.loads((Path(args.run_dir)/'manifest.json').read_text())
    job=next(j for j in manifest['jobs'] if j['id']==args.job)
    SCENARIO=job['scenario']
    G.T.FEATURES=features_for(SCENARIO)
    G.prepare=prepare
    G.run_job(job,args.run_dir,args.smoke)
