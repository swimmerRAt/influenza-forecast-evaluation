"""Fold-local 30-trial GBM tuning, train-only final fitting and persistence."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import optuna
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from availability_data import AvailabilityFold, set_panel, key_rows
from splits import make_folds
from dataset import AGE_GROUPS
from tune_baselines import _space

optuna.logging.set_verbosity(optuna.logging.WARNING)


def run(run_dir,scenario,fold_id,smoke=False):
    run_dir=Path(run_dir); out=run_dir/('baseline_smoke' if smoke else 'baselines')/f'{scenario}_{fold_id}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists(): return
    started=time.monotonic()
    set_panel(run_dir/'inputs'/('kr_weekly_panel_legacy.csv' if scenario=='L1' else 'kr_weekly_panel.csv'))
    fold=next(f for f in make_folds(nested=True) if f.fold_id==fold_id)
    data=[]
    for age in AGE_GROUPS:
        fd=AvailabilityFold(fold,age,scenario)
        _,x,y=fd.windows('train'); anchor=x[:,-1,fd.features.index('ili')]
        flat=x.reshape(len(x),-1); sc=StandardScaler().fit(flat)
        va={}
        for h in range(1,5):
            t,j=fd.test_targets(h,'val'); z=fd.window_at(t)
            va[h]=(sc.transform(z.reshape(len(z),-1)),z[:,-1,fd.features.index('ili')],fd.y[j])
        data.append((fd,sc,sc.transform(flat),y,anchor,va))
    def objective(trial):
        params=_space(trial,'lightgbm'); total=0.; n=0
        for fd,sc,x,y,anchor,va in data:
            for h,(xv,av,yv) in va.items():
                model=LGBMRegressor(verbose=-1,random_state=0,n_jobs=1,**params).fit(x,y[:,h-1]-anchor)
                pred=np.clip(model.predict(xv)+av,0,None)
                total+=np.abs(pred-yv).sum(); n+=len(pred)
        return total/n  # Preserve original GBM trial criterion (native-unit tune MAE).
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective,n_trials=1 if smoke else 30)
    study.trials_dataframe().to_csv(out/'trials.csv',index=False)
    rows=[]
    for fd,sc,x,y,anchor,va in data:
        lookup={(r['split'],r['horizon'],r['date']):r for r in key_rows(fold,fd)}
        for h in range(1,5):
            model=LGBMRegressor(verbose=-1,random_state=0,n_jobs=1,**study.best_params).fit(x,y[:,h-1]-anchor)
            for split in ('val','cal','test'):
                t,j=fd.test_targets(h,split); z=fd.window_at(t)
                anc=z[:,-1,fd.features.index('ili')]
                pred=np.clip(model.predict(sc.transform(z.reshape(len(z),-1)))+anc,0,None)
                for target,p,a in zip(j,pred,anc):
                    row=lookup[(split,h,str(pd.Timestamp(fd.dates[target]).date()))]
                    rows.extend([dict(row,scenario=scenario,model='gbm',y_pred=float(p)),
                                 dict(row,scenario=scenario,model='persistence',y_pred=float(a))])
    pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
    (out/'complete.json').write_text(json.dumps(dict(scenario=scenario,fold=fold_id,smoke=smoke,
        seconds=time.monotonic()-started,best_params=study.best_params,tune_mae=study.best_value,
        trials=len(study.trials),final_fit='train only; tune excluded to preserve split separation'),indent=2))
    print('DONE BASELINE',scenario,fold_id,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True)
    p.add_argument('--scenario',required=True);p.add_argument('--fold',required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run(a.run_dir,a.scenario,a.fold,a.smoke)
