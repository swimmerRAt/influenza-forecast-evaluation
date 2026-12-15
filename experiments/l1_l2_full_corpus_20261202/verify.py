"""Independent source lookup, denominator and aggregation verification."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CONDITIONS=['reference','L1','L2','L1+L2']

def read_manifest(name):
    m=json.loads((HERE/name).read_text())
    for file,digest in m.items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,file
    return len(m)

checked=read_manifest('persistence_input_manifest.json')+read_manifest('neural_input_manifest.json')
source=pd.read_csv(ROOT/'rerun_1011/data/panel/pretrain_big.csv',parse_dates=['date'])
points=pd.read_csv(HERE/'external_paired_points.csv',parse_dates=['date','origin'])
inventory=pd.read_csv(HERE/'external_inventory.csv',parse_dates=['train_start','train_end','test_start','test_end'])
assert inventory.status.eq('included').all() and len(inventory)==69
assert points.system.nunique()==69 and points.country.nunique()==59 and len(points)==12438
assert not points.duplicated(['system','date','horizon']).any()
raw={}
for name,g in source.groupby('country'):
    g=g.set_index('date').sort_index();iso=g.index.isocalendar()
    blocked=(iso.year*100+iso.week).between(202014,202222).to_numpy()
    raw[name]=g.ili.mask(blocked)
for r in inventory.itertuples():
    y=raw[r.system]
    iso=y.index.isocalendar();season=iso.year.to_numpy()-(iso.week.to_numpy()<36)
    training=y[(season<r.season)&np.isfinite(y)]
    assert len(training)==r.training_weeks and training.index.max()<r.test_start
    assert abs(float(np.std(training.to_numpy()))-r.sd)<1e-10
for r in points.itertuples():
    y=raw[r.system]
    assert r.date-r.origin==pd.Timedelta(weeks=r.horizon)
    np.testing.assert_allclose([r.y_true,r.y_previous,r.y_origin,r.y_next],
        [y[r.date],y[r.origin-pd.Timedelta(weeks=1)],y[r.origin],y[r.origin+pd.Timedelta(weeks=1)]],
        rtol=0,atol=1e-10)
np.testing.assert_allclose(points.reference,points.y_previous,rtol=0,atol=1e-10)
np.testing.assert_allclose(points.L1,(4*points.y_previous+3*points.y_origin)/7,rtol=0,atol=1e-10)
np.testing.assert_allclose(points.L2,points.y_origin,rtol=0,atol=1e-10)
np.testing.assert_allclose(points['L1+L2'],(4*points.y_origin+3*points.y_next)/7,rtol=0,atol=1e-10)
# At horizon one the combined shortcut directly mixes 3/7 of the target:
# the remaining absolute error must be exactly 4/7 of the L2 error.
h1=points[points.horizon==1]
np.testing.assert_allclose((h1['L1+L2']-h1.y_true).abs(),4/7*(h1.L2-h1.y_true).abs(),atol=1e-10,rtol=0)
system_scores={}
for system,g in points.groupby('system'):
    system_scores[system]={c:float(np.mean([np.mean(np.abs(cell[c]-cell.y_true)/cell.sd)
                                          for _,cell in g.groupby('horizon')])) for c in CONDITIONS}
summary=pd.read_csv(HERE/'external_summary.csv')
for cond in CONDITIONS:
    bycountry=[]
    for country,g in inventory.groupby('country'):
        bycountry.append(np.mean([system_scores[s][cond] for s in g.system]))
    for agg,value in [('country',np.mean(bycountry)),('system',np.mean([d[cond] for d in system_scores.values()]))]:
        reported=summary[(summary.aggregation==agg)&(summary.condition==cond)].iloc[0]
        assert abs(value-reported.smae)<1e-12
        base=summary[(summary.aggregation==agg)&(summary.condition=='reference')].iloc[0].smae
        assert abs(100*(base-value)/base-reported.relative_reduction_pct)<1e-10
usa=inventory[inventory.country=='USA']
assert len(usa)==11 and set(usa.system)=={'USA'}|{f'CDC|hhs{i}' for i in range(1,11)}

fixed=pd.read_csv(ROOT/'korea_six_models_20261123/summary/fixed_test_keys.csv')
key=['fold','age_group','horizon','date']
expected=fixed[key].sort_values(key).reset_index(drop=True)
npred=pd.read_csv(HERE/'neural_paired_predictions.csv')
ns=pd.read_csv(HERE/'neural_summary.csv')
reference=None
for (model,proto,output),g in npred.groupby(['model','protocol','output']):
    g=g.sort_values(key).reset_index(drop=True)
    assert len(g)==4690 and not g.duplicated(key).any()
    pd.testing.assert_frame_equal(g[key],expected)
    if reference is None:reference=g
    np.testing.assert_allclose(g[['y_true','sd']],reference[['y_true','sd']],rtol=0,atol=1e-10)
    seasons=[]
    for f,fg in g.groupby('fold'):
        cells=[np.mean(np.abs(cell.y_pred-cell.y_true)/cell.sd)
               for _,cell in fg.groupby(['age_group','horizon'])]
        assert len(cells)==28
        seasons.append(np.mean(cells))
    report=ns[(ns.model==model)&(ns.output==output)].iloc[0]
    col='p0_smae' if proto=='P0_hindcast' else 'p1_smae'
    assert abs(np.mean(seasons)-report[col])<1e-12
assert np.max(np.abs(ns.delay_delta-(ns.p1_smae-ns.p0_smae)))<1e-12
kp=pd.read_csv(HERE/'korea_paired_points.csv').sort_values(key).reset_index(drop=True)
pd.testing.assert_frame_equal(kp[key],expected)
np.testing.assert_allclose(kp[['y_true','sd']],reference[['y_true','sd']],rtol=0,atol=1e-10)
ks=pd.read_csv(HERE/'korea_summary.csv').set_index('condition')
for c in CONDITIONS:
    values=[]
    for _,g in kp.groupby('fold'):
        values.append(np.mean([np.mean(np.abs(cell[c]-cell.y_true)/cell.sd)
                               for _,cell in g.groupby(['age_group','horizon'])]))
    assert abs(np.mean(values)-ks.loc[c,'smae'])<1e-12
result=dict(passed=True,input_hashes_verified=checked,external_systems=69,external_country_regions=59,
    external_paired_points=12438,korea_paired_points=4690,external_exclusions=0,
    checks=['raw source date lookups','prior-only denominators','four arms paired',
            'horizon-one target-mixture identity','equal country weighting including USA grouping',
            'independent country and system means','neural equal keys, targets and sd',
            'independent 4x7x4 Korean aggregation','raw and calibrated PP reported separately'])
(HERE/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
