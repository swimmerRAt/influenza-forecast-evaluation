"""Score complete ensembles on frozen keys, with paired seasonal/block effects."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

KEY=['fold','split','age_group','horizon','date']
GRID=np.round(np.arange(.8,1.401,.02),2)


def score(frame,column='y_pred'):
    z=(frame[column]-frame.y_true).abs()/frame.sd
    return z.groupby([frame.age_group,frame.horizon]).mean().mean()


def calibrated(e,scenario,model,label,keep):
    scales={};records=[]
    for (fold,h),cal in e[e.split=='cal'].groupby(['fold','horizon']):
        losses=[((k*cal.y_pred-cal.y_true).abs()/cal.sd).groupby(cal.age_group).mean().mean() for k in GRID]
        k=1. if model=='persistence' else float(GRID[np.argmin(losses)])
        scales[fold,h]=k
        records.append(dict(scenario=scenario,model=model,ensemble=label,fold=fold,horizon=h,k=k))
    test=e[e.split=='test'].merge(keep[KEY],on=KEY,validate='one_to_one',how='inner')
    assert len(test)==len(keep),'Missing frozen keys'
    test['pred_cal']=test.y_pred*[scales[f,h] for f,h in zip(test.fold,test.horizon)]
    test['scenario'],test['model'],test['ensemble']=scenario,model,label
    test['ae_raw']=(test.y_pred-test.y_true).abs()/test.sd
    test['ae_cal']=(test.pred_cal-test.y_true).abs()/test.sd
    return test,records


def summarize(run):
    run=Path(run);manifest=json.loads((run/'manifest.json').read_text())
    for folder,jobs in [('jobs',manifest['jobs']),('baselines',manifest['baseline_jobs'])]:
        missing=[j['id'] for j in jobs if not (run/folder/j['id']/'complete.json').exists()]
        if missing:raise ValueError(f'Incomplete {folder}: {len(missing)}; no partial ensemble scoring')
    fixed=pd.read_csv(run/'inputs/fixed_keys.csv',dtype={'age_group':str})
    keep=fixed[fixed.split=='test'];assert len(keep)==4662
    outputs=[];multipliers=[];selections=[];resource=[];legacy_scores=[]
    for scenario in manifest['scenarios']:
        for model in ('blocked','dlinear'):
            jobs=[j for j in manifest['jobs'] if j['scenario']==scenario and j['experiment']==model]
            assert len(jobs)==80
            raw=pd.concat([pd.read_csv(run/'jobs'/j['id']/'predictions.csv',dtype={'age_group':str}) for j in jobs],ignore_index=True)
            assert not raw.duplicated(KEY+['variant','seed']).any()
            assert (raw.groupby(KEY).size()==20).all()
            assert (raw.groupby(KEY)[['y_true','sd']].nunique()==1).all().all()
            candidates={}
            for label,sub in [('E4',raw)]+[(f'A{v}',raw[raw.variant==v]) for v in range(1,5)]:
                e=sub.groupby(KEY,as_index=False).agg(y_true=('y_true','first'),sd=('sd','first'),
                    high_threshold=('high_threshold','first'),y_pred=('y_pred','mean'))
                candidates[label]=e
                test,cal=calibrated(e,scenario,model,label,keep);outputs.append(test);multipliers+=cal
                if scenario=='L1' and label=='E4':
                    oldkeep=e[e.split=='test'][KEY];assert len(oldkeep)==4690
                    oldtest,_=calibrated(e,scenario,model,label,oldkeep)
                    for fold,z in oldtest.groupby('fold'):
                        legacy_scores.append(dict(model=model,fold=fold,keys='historical4690',raw=score(z),calibrated=score(z,'pred_cal')))
                    for fold,z in test.groupby('fold'):
                        legacy_scores.append(dict(model=model,fold=fold,keys='common4662',raw=score(z),calibrated=score(z,'pred_cal')))
            selected=[]
            for fold in ('F2','F3','F4','F5'):
                values={label:score(e[(e.fold==fold)&(e.split=='val')]) for label,e in candidates.items()}
                winner=min(values,key=values.get) # E4,A1,A2,A3,A4 tie order.
                selections.append(dict(scenario=scenario,model=model,fold=fold,selected=winner,
                                       **{f'tune_{k}':v for k,v in values.items()}))
                selected.append(candidates[winner][candidates[winner].fold==fold])
            test,cal=calibrated(pd.concat(selected),scenario,model,'selected',keep)
            outputs.append(test);multipliers+=cal
            for j in jobs:
                z=json.loads((run/'jobs'/j['id']/'complete.json').read_text())
                resource.append(dict(j,seconds=z['seconds'],parameters=z['parameters'],peak_gpu_memory_mib=z['peak_gpu_memory_mib']))
        base=pd.concat([pd.read_csv(run/'baselines'/f'{scenario}_{f}'/'predictions.csv',dtype={'age_group':str})
                        for f in ('F2','F3','F4','F5')],ignore_index=True)
        for model in ('gbm','persistence'):
            test,cal=calibrated(base[base.model==model],scenario,model,'E4',keep)
            outputs.append(test);multipliers+=cal
            if scenario=='L1':
                e=base[base.model==model];oldkeep=e[e.split=='test'][KEY];assert len(oldkeep)==4690
                oldtest,_=calibrated(e,scenario,model,'E4',oldkeep)
                for cohort,frame in [('historical4690',oldtest),('common4662',test)]:
                    for fold,z in frame.groupby('fold'):
                        legacy_scores.append(dict(model=model,fold=fold,keys=cohort,raw=score(z),calibrated=score(z,'pred_cal')))
    allpred=pd.concat(outputs,ignore_index=True)
    reference=keep[KEY+['y_true','sd']]
    checked=allpred.merge(reference,on=KEY,suffixes=('','_fixed'),validate='many_to_one')
    assert np.allclose(checked.y_true,checked.y_true_fixed) and np.allclose(checked.sd,checked.sd_fixed)
    out=run/'summary';out.mkdir(exist_ok=True)
    allpred.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(multipliers).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selection.csv',index=False)
    pd.DataFrame(resource).to_csv(out/'resources.csv',index=False)
    pd.DataFrame(legacy_scores).to_csv(out/'legacy_scoring_set_bridge.csv',index=False)
    strata=allpred.groupby(['scenario','model','ensemble','fold','age_group','horizon'])[['ae_raw','ae_cal']].mean()
    strata.to_csv(out/'metrics_by_season_age_horizon.csv')
    seasons=strata.groupby(level=['scenario','model','ensemble','fold']).mean()
    seasons.to_csv(out/'metrics_by_season.csv')
    strata.groupby(level=['scenario','model','ensemble','fold','horizon']).mean().to_csv(out/'metrics_by_season_horizon.csv')
    means=seasons.groupby(level=['scenario','model','ensemble']).mean()
    means.to_csv(out/'mean_smae.csv')
    means.xs('E4',level='ensemble').groupby(level='scenario').rank(method='min').to_csv(out/'rank_changes.csv')
    # All weather/detection arms must leave persistence unchanged.
    p=allpred[(allpred.model=='persistence')&(allpred.ensemble=='E4')]
    assert (p.groupby(KEY).y_pred.nunique()==1).all()
    primary=allpred[allpred.ensemble=='E4'].copy()
    keys=sorted(set(zip(primary.scenario,primary.model)))
    folds=['F2','F3','F4','F5'];means4={}
    for key in keys:
        z=seasons.loc[(key[0],key[1],'E4')].reindex(folds)
        means4[key]=z.ae_cal.to_numpy()
    contrasts={}
    for model in ('blocked','dlinear','gbm','persistence'):
        for d in (1,2):
            for w in 'BCD':contrasts[f'{model}:{w}{d}-A{d}']=[((f'{w}{d}',model),1),((f'A{d}',model),-1)]
            contrasts[f'{model}:C{d}-B{d}']=[((f'C{d}',model),1),((f'B{d}',model),-1)]
        for w in 'ABCD':contrasts[f'{model}:{w}2-{w}1']=[((f'{w}2',model),1),((f'{w}1',model),-1)]
        contrasts[f'{model}:weather_delay_interaction']=[(('B2',model),1),(('A2',model),-1),(('B1',model),-1),(('A1',model),1)]
        if 'L1' in manifest['scenarios']:contrasts[f'{model}:rebuilt_A1-legacy_L1']=[(('A1',model),1),(('L1',model),-1)]
    for s in manifest['scenarios']:
        for m in ('dlinear','gbm'):contrasts[f'{s}:PP-{m}']=[((s,'blocked'),1),((s,m),-1)]
    paired=[]
    for name,terms in contrasts.items():
        diff=sum(weight*means4[key] for key,weight in terms)
        se=diff.std(ddof=1)/2;half=student_t.ppf(.975,3)*se
        paired.append(dict(contrast=name,mean=diff.mean(),t_low=diff.mean()-half,t_high=diff.mean()+half,
                           **dict(zip(folds,diff))))
    paired=pd.DataFrame(paired)
    boot_results=[]
    for block in (4,8):
        rng=np.random.default_rng(20261111+block);scores={key:np.zeros(2000) for key in keys}
        for fold in folds:
            z=primary[primary.fold==fold]
            dates=sorted(z.date.unique());n=len(dates)
            starts=rng.integers(0,n-block+1,size=(2000,int(np.ceil(n/block))))
            idx=(starts[:,:,None]+np.arange(block)).reshape(2000,-1)[:,:n]
            counts=np.zeros((2000,n))
            np.add.at(counts,(np.repeat(np.arange(2000),n),idx.ravel()),1)
            for key in keys:
                q=z[(z.scenario==key[0])&(z.model==key[1])].pivot(index='date',columns=['age_group','horizon'],values='ae_cal').reindex(dates)
                a=q.to_numpy();den=counts@np.isfinite(a).astype(float)
                if (den==0).any():raise ValueError('Bootstrap sampled an empty cell')
                scores[key]+=((counts@np.nan_to_num(a))/den).mean(axis=1)/4
        for name,terms in contrasts.items():
            dist=sum(weight*scores[key] for key,weight in terms)
            lo,hi=np.quantile(dist,[.025,.975]);boot_results.append(dict(contrast=name,block_weeks=block,low=lo,high=hi))
    paired.to_csv(out/'paired_differences.csv',index=False)
    pd.DataFrame(boot_results).to_csv(out/'paired_block_intervals.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for d,ax in zip((1,2),axes):
        for mi,model in enumerate(('blocked','dlinear','gbm')):
            y=[float(paired.loc[paired.contrast==f'{model}:{w}{d}-A{d}','mean'].iloc[0]) for w in 'BCD']
            ax.plot(np.arange(3)+mi*.06,y,'o-',label=model)
        ax.axhline(0,color='gray',linewidth=.7);ax.set_xticks(range(3),['B − A','C − A','D − A'])
        ax.set_title(f'Detection lag {d} week(s)');ax.set_ylabel('Paired calibrated sMAE difference')
    axes[1].legend();fig.tight_layout();fig.savefig(out/'weather_effect.pdf');fig.savefig(out/'weather_effect.png',dpi=180);plt.close(fig)
    table=means.xs('E4',level='ensemble').reset_index()
    text=['# Availability experiment results','',
        'Retrospective, final-vintage, assumed Thursday 18:00 KST. Four development seasons; 4,662 fixed keys.',
        'All neural members and GBM trials completed. Raw and calibrated errors use equal season weights.','',
        table.to_string(index=False),'',
        'L1 is the legacy-weather bridge, not a ninth availability policy. The matched DLinear recipe and train-only GBM fitting differ from some historical comparators.',
        'Paired intervals are exploratory; block intervals condition on fitted models and the observed seasons.']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n')
    (out/'complete.json').write_text(json.dumps(dict(neural_jobs=len(manifest['jobs']),baseline_jobs=len(manifest['baseline_jobs']),test_keys=4662,bootstrap_replicates=2000,complete=True),indent=2))
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);a=p.parse_args();summarize(a.run_dir)
