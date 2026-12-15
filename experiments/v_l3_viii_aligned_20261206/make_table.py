"""Table V-L3 aligned with VIII: fold-local row = VIII locked ensembles; pooled rows from matched_protocol L3.
Aggregation only (no training, no selection). Paired 4/8-week origin block bootstrap of pooled - local."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;M=ROOT/'matched_protocol_20261205'
sys.path.insert(0,str(M))
from common import KEY,score,js,sha,now,dump
import phase_analysis as P
import pandas as pd,numpy as np

base=pd.read_csv(M/'baseline_predictions.csv')
viii=pd.read_csv(ROOT/'korea_six_models_20261123/summary/comparison.csv').set_index('model').smae_raw
ctx=pd.read_csv(M/'summary/phase_context.csv')
fixed=pd.read_csv(ROOT/'korea_six_models_20261123/summary/fixed_test_keys.csv')[KEY].sort_values(KEY).reset_index(drop=True)
lock=js(M/'arms/l3_pooled/selection_locked.json');assert lock['test_scoring_before_lock'] is False
assert js(M/'arms/l3_pooled/single_configuration_locked.json')['selection_uses_validation_only']
pooled={'pooled_ensemble':pd.read_csv(M/'summary/l3_ensemble_predictions.csv'),
        'pooled_single5':pd.read_csv(M/'summary/l3_single5_predictions.csv')}
old=pd.read_csv(ROOT/'l3_selection_20261202/comparison.csv') if (ROOT/'l3_selection_20261202/comparison.csv').exists() else None
rows=[];cis=[]
for model in ['PP-Former','PatchTST']:
    loc=base[base.model.eq(model)&base.split.eq('test')].sort_values(KEY).reset_index(drop=True)
    assert loc[KEY].astype(str).equals(fixed.astype(str))
    r=dict(model=model,local=score(loc))
    assert abs(r['local']-viii[model])<1e-12, model
    for name,d in pooled.items():
        t=d[d.model.eq(model)&d.split.eq('test')].sort_values(KEY).reset_index(drop=True)
        assert t[KEY].astype(str).equals(fixed.astype(str))
        np.testing.assert_allclose(t[['y_true','sd']],loc[['y_true','sd']],atol=1e-10,rtol=0)
        r[name]=score(t);r[name+'_members']=sorted(d[d.model.eq(model)].groupby('fold').members.first().tolist())
        x=loc[KEY+['y_true','sd','y_pred']].rename(columns={'y_pred':'full_pred'}).merge(t[KEY+['y_pred']],on=KEY,validate='one_to_one').merge(ctx,on=KEY,validate='one_to_one')
        x['full_error']=(x.full_pred-x.y_true).abs()/x.sd;x['variant_error']=(x.y_pred-x.y_true).abs()/x.sd;x['delta']=x.variant_error-x.full_error
        ci=P.intervals(x);ci=ci[ci.phase.eq('all')].assign(model=model,condition=name);cis.append(ci)
    rows.append(r)
tab=pd.DataFrame(rows)
for n in pooled:tab[n+'_delta']=tab[n]-tab.local
ci=pd.concat(cis,ignore_index=True)
tab.to_csv(HERE/'table_v_l3.csv',index=False);ci.to_csv(HERE/'block_bootstrap_intervals.csv',index=False)
trad=pd.read_csv(M/'summary/l3_table.csv').set_index('model')
dump(HERE/'checks.json',dict(passed=True,local_equals_viii=True,fixed_4690_keys=True,targets_sd_equal=True,
     test_scoring_before_lock=False,created=now(),code_sha256=sha(Path(__file__))))
print(tab.round(5).to_string(index=False));print(ci[['model','condition','block_weeks','delta','lower95','upper95']].round(4).to_string(index=False))
print(trad.loc[['Ridge-AT','GBM-AT'],['local','pooled']])
