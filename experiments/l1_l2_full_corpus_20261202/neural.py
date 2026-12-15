"""Korean L2 replay, removing every 40-system PP member."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SRC=ROOT/'rerun_1011/src'
RES=ROOT/'rerun_1011/results'
sys.path.insert(0,str(SRC))
import lag_p0_eval_1105 as L
import eval_ext as E
import train as T
import improve_stage2 as ST

KEY=['fold','age_group','horizon','date']
PKEY=KEY+['split']
PROTOS=['P0_hindcast','P1b_realtime']
MODELS=['PP-Former','Cola-GNN','PatchTST variant']
ARMS=['peakaware_cj_A1','peakaware_cj_A3']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False,default=str)+'\n')

def score(g):
    z=(g.y_pred-g.y_true).abs()/g.sd
    return z.groupby([g.fold,g.age_group,g.horizon]).mean().groupby('fold').mean()

def pp_files(proto):
    if proto=='P0_hindcast':
        return [RES/f'preds_losszoo_{proto}_s2_cj_A{i}_lag1105_s{s}.csv' for i in [1,3] for s in range(5)]
    return [RES/f'preds_losszoo_{proto}_s2_cj_A{i}_{suffix}.csv' for i in [1,3] for suffix in ['hb','hb34']]

def pp_raw(proto):
    frames=[]
    for path in pp_files(proto):
        d=pd.read_csv(path,usecols=L.USE)
        frames.append(d[d.family.isin(ARMS)&d.condition.eq('C_pinball75')])
    d=pd.concat(frames,ignore_index=True)
    assert set(d.protocol)=={proto} and set(d.family)==set(ARMS)
    assert set(d.seed)==set(range(5)) and set(d.fold)==set(L.FOLDS)
    d.date=pd.to_datetime(d.date,format='mixed').dt.normalize()
    assert not d.duplicated(PKEY+['family','seed']).any()
    grouped=d.groupby(PKEY)
    assert grouped.size().eq(10).all()
    assert grouped.y_true.nunique().eq(1).all()
    expected={(a,s) for a in ARMS for s in range(5)}
    assert all(set(zip(g.family,g.seed))==expected for _,g in grouped)
    return grouped.agg(y_true=('y_true','first'),y_pred=('y_pred','mean')).reset_index()

def add_sd(g,ctx):
    g=g.copy();g['sd']=[ctx[f,a]['sd'] for f,a in zip(g.fold,g.age_group)]
    return g

def calibrate(g):
    multipliers=[]
    for (f,h),cal in g[g.split=='cal'].groupby(['fold','horizon']):
        errors=[]
        for k in L.GRID:
            err=(k*cal.y_pred-cal.y_true).abs()/cal.sd
            errors.append(err.groupby(cal.age_group).mean().mean())
        multipliers.append(dict(fold=f,horizon=int(h),multiplier=float(L.GRID[np.argmin(errors)])))
    assert len(multipliers)==16
    scale={(x['fold'],x['horizon']):x['multiplier'] for x in multipliers}
    g=g.copy();g.y_pred*= [scale[f,h] for f,h in zip(g.fold,g.horizon)]
    return g,multipliers

def corpus_window_audit():
    d=pd.read_csv(ROOT/'rerun_1011/data/panel/pretrain_big.csv',parse_dates=['date'])
    rows=[]
    for fold in T.make_folds(nested=True):
        fd=T.FoldData(fold,T.AGE_GROUPS[0],seq_len=16)
        cutoff=pd.Timestamp(fd.df.loc[fd.te_idx[0],'date'])
        for proto in PROTOS:
            cfg=T.TrainConfig(protocol=proto,seq_len=16)
            lag=max(cfg.lag_map.values(),default=0)
            for system,g in d[d.date<cutoff].groupby('country'):
                g=g.sort_values('date');v=g.valid.to_numpy(bool)
                n=sum(v[t-15-lag:t+1].all() and v[t+1:t+5].all()
                      for t in range(15+lag,len(v)-4)) if v.sum()>=25 else 0
                rows.append(dict(fold=fold.fold_id,protocol=proto,system=system,cutoff_exclusive=cutoff,
                                 source_windows=int(n),last_source_date=g.date.max()))
    a=pd.DataFrame(rows)
    a.to_csv(HERE/'pp_source_window_audit.csv',index=False)
    # This reconstructs eligible windows, not the random 85% training membership.
    return a[a.source_windows>0].groupby(['fold','protocol']).agg(eligible_systems=('system','nunique'),windows=('source_windows','sum')).reset_index()

def main():
    for arm in ['cj_A1','cj_A3']:
        assert ST.VARIANTS[arm][1]['pretrain_sources']==['big']
    assert ST.VARIANTS['cj_A3'][1]['_joint_src']=='big'
    files=[]
    for proto in PROTOS:
        files+=pp_files(proto)
        for m in ['Cola-GNN','PatchTST']:files+=L.files(m,proto)
    source_files=[SRC/f for f in ['lag_p0_eval_1105.py','lag_p0_train_1105.py','improve_stage2.py','train.py','dataset.py','protocol.py','dl_baselines.py','loss_zoo.py','colagnn_run.py']]
    files+=source_files+[ROOT/'rerun_1011/data/panel/pretrain_big.csv',ROOT/'rerun_1011/data/panel/kr_weekly_panel.csv',HERE/'PROTOCOL_KO.md',Path(__file__)]
    dump(HERE/'neural_input_manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))})
    ctx=E._fold_ctx()
    expected=pd.read_csv(ROOT/'korea_six_models_20261123/summary/fixed_test_keys.csv')
    expected.date=pd.to_datetime(expected.date)
    expected=expected[KEY].sort_values(KEY).reset_index(drop=True)
    assert len(expected)==4690
    assembled={};selections=[];calibration=[];availability=[]
    for proto in PROTOS:
        pp=add_sd(pp_raw(proto),ctx)
        assembled['PP-Former',proto,'raw']=pp
        calibrated,factors=calibrate(pp)
        assembled['PP-Former',proto,'calibrated']=calibrated
        calibration += [dict(protocol=proto,**x) for x in factors]
        for model in ['Cola-GNN','PatchTST']:
            raw=L.raw(model,proto)
            e=L.ensemble(raw,3 if model=='Cola-GNN' else 5)
            if model=='PatchTST':
                # All candidate validation sets must agree before selection.
                for f,g in e[e.split=='val'].groupby('fold'):
                    sets=[set(map(tuple,sub[PKEY].to_numpy())) for _,sub in g.groupby('condition')]
                    assert all(s==sets[0] for s in sets)
                e,picks=L.select_by_validation(model,proto,e,ctx)
                selections+=picks.to_dict('records')
            else:e=e.drop(columns='condition')
            label='PatchTST variant' if model=='PatchTST' else model
            assembled[label,proto,'raw']=add_sd(e,ctx)
    pd.DataFrame(selections).to_csv(HERE/'neural_validation_selection.csv',index=False)
    pd.DataFrame(calibration).to_csv(HERE/'pp_calibration_sensitivity_factors.csv',index=False)
    dump(HERE/'neural_selection_locked.json',dict(pp_arms=ARMS,pp_seeds=list(range(5)),pp_loss='C_pinball75',
        primary_output='raw',validation_selections=selections,protocol_sha256=sha(HERE/'PROTOCOL_KO.md')))
    frames=[];seasons=[]
    reference=None
    for (model,proto,output),d in assembled.items():
        te=d[d.split=='test'].copy()
        assert not te.duplicated(KEY).any()
        availability.append(dict(model=model,protocol=proto,output=output,n_available=len(te),n_fixed=4690))
        te=te.merge(expected,on=KEY,how='inner',validate='one_to_one').sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(te[KEY],expected)
        assert np.isfinite(te[['y_true','y_pred','sd']]).all().all()
        if reference is None:reference=te
        np.testing.assert_allclose(te[['y_true','sd']],reference[['y_true','sd']],rtol=0,atol=1e-10)
        te['model']=model;te['protocol']=proto;te['output']=output
        frames.append(te)
        for f,smae in score(te).items():
            seasons.append(dict(model=model,protocol=proto,output=output,fold=f,smae=smae,n=int((te.fold==f).sum())))
    points=pd.concat(frames,ignore_index=True)
    points.to_csv(HERE/'neural_paired_predictions.csv',index=False)
    sea=pd.DataFrame(seasons);sea.to_csv(HERE/'neural_season_scores.csv',index=False)
    pd.DataFrame(availability).to_csv(HERE/'neural_availability.csv',index=False)
    summary=[]
    for (model,output),g in sea.groupby(['model','output'],sort=False):
        pivot=g.pivot(index='fold',columns='protocol',values='smae')
        delta=pivot.P1b_realtime-pivot.P0_hindcast
        summary.append(dict(model=model,output=output,p0_smae=pivot.P0_hindcast.mean(),p1_smae=pivot.P1b_realtime.mean(),
            delay_delta=delta.mean(),seasons_delay_worse=int((delta>0).sum()),n_points=4690))
    summary=pd.DataFrame(summary);summary.to_csv(HERE/'neural_summary.csv',index=False)
    old=pd.read_csv(RES/'lag_p0_1105/summary.csv').query("scope=='shared_all_four'").set_index('model')
    for model in ['Cola-GNN','PatchTST']:
        label='PatchTST variant' if model=='PatchTST' else model
        row=summary[(summary.model==label)&(summary.output=='raw')].iloc[0]
        np.testing.assert_allclose([row.p0_smae,row.p1_smae],[old.loc[model,'p0_smae'],old.loc[model,'p1b_smae']],atol=1e-12,rtol=0)
    srcaudit=corpus_window_audit()
    srcaudit.to_csv(HERE/'pp_source_window_summary.csv',index=False)
    dump(HERE/'neural_checks.json',dict(passed=True,new_training=False,reused_separately_trained_protocols=True,
        pp_exact_two_big_arms_five_seeds=True,n_points=4690,equal_keys_targets_sd=True,old_comparators_reproduced=True,
        pretraining_corpus_systems=69,pretraining_country_regions=59,
        eligible_source_windows_reconstruction=srcaudit.to_dict('records')))
    print(summary.to_string(index=False));print(srcaudit.to_string(index=False))

if __name__=='__main__':main()
