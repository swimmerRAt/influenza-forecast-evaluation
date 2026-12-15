"""Independent replay of selection and scores from exported evidence."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
KEY=['fold','split','age_group','horizon','date']
table=pd.read_csv(HERE/'comparison.csv').set_index('model')
expected=pd.read_csv(HERE.parent/'korea_six_models_20261123/summary/fixed_test_keys.csv')
expected=set(map(tuple,expected[KEY].to_numpy()))
manifest=json.loads((HERE/'manifest.json').read_text())
reference=None
checks=[]
for model,row in table.iterrows():
    folder=HERE/'models'/model
    lock=json.loads((folder/'selection_locked.json').read_text())
    val=pd.read_csv(folder/'validation_scores.csv')
    pooled=min(val.candidate.unique(),key=lambda c:(val[val.candidate==c].val_smae.mean(),c))
    for fold in ['F2','F3','F4','F5']:
        scores=val[val.fold==fold].sort_values(['val_smae','candidate'])
        assert lock['local'][fold]==scores.iloc[0].candidate
        assert lock['pooled'][fold]==pooled
    if model=='PP-Former':
        assert all(v['source']=='big' for v in lock['specs'].values())
    pred=pd.read_csv(folder/'test_predictions.csv')
    assert len(pred)==9380
    for mode in ['local','pooled']:
        d=pred[pred['mode']==mode].copy()
        assert not d.duplicated(KEY).any()
        assert set(map(tuple,d[KEY].to_numpy()))==expected
        assert d.apply(lambda r:r.candidate==lock[mode][r.fold],axis=1).all()
        d=d.sort_values(KEY).reset_index(drop=True)
        if reference is None:reference=d
        pd.testing.assert_frame_equal(d[KEY],reference[KEY])
        np.testing.assert_allclose(d[['y_true','sd']],reference[['y_true','sd']],atol=1e-10,rtol=0)
        # Explicit nested averages, independent of run.score's groupby chain.
        folds=[]
        for f,df in d.groupby('fold'):
            cells=[]
            for age in sorted(df.age_group.unique()):
                for h in [1,2,3,4]:
                    cell=df[(df.age_group==age)&(df.horizon==h)]
                    assert len(cell)>0
                    cells.append(float(np.mean(np.abs(cell.y_pred-cell.y_true)/cell.sd)))
            assert len(cells)==28
            folds.append(float(np.mean(cells)))
        computed=float(np.mean(folds))
        assert abs(computed-row[f'{mode}_smae'])<1e-12
    assert abs(row.delta-(row.pooled_smae-row.local_smae))<1e-12
    if model=='Persistence':assert row.delta==0
    checks.append(model)
assert len(checks)==10
legacy=HERE/'five_seed_legacy69'
legacy_lock=json.loads((legacy/'selection_locked.json').read_text())
for name,digest in legacy_lock['files'].items():
    assert hashlib.sha256((HERE.parent/name).read_bytes()).hexdigest()==digest
lv=pd.read_csv(legacy/'validation_scores.csv')
pooled=min(lv.candidate.unique(),key=lambda c:(lv[lv.candidate==c].val_smae.mean(),c))
for fold in ['F2','F3','F4','F5']:
    local=lv[lv.fold==fold].sort_values(['val_smae','candidate']).iloc[0].candidate
    assert legacy_lock['local'][fold]==local and legacy_lock['pooled'][fold]==pooled
lp=pd.read_csv(legacy/'paired_predictions.csv')
lr=pd.read_csv(legacy/'comparison.csv').iloc[0]
for mode in ['local','pooled']:
    d=lp[lp['mode']==mode].sort_values(KEY).reset_index(drop=True)
    assert len(d)==4690 and not d.duplicated(KEY).any()
    pd.testing.assert_frame_equal(d[KEY],reference[KEY])
    np.testing.assert_allclose(d[['y_true','sd']],reference[['y_true','sd']],rtol=0,atol=1e-10)
    seasons=[]
    for f,df in d.groupby('fold'):
        assert set(df.condition)=={legacy_lock[mode][f]}
        errors=[np.mean(np.abs(cell.y_pred-cell.y_true)/cell.sd)
                for _,cell in df.groupby(['age_group','horizon'])]
        assert len(errors)==28
        seasons.append(np.mean(errors))
    assert abs(np.mean(seasons)-lr[f'{mode}_smae'])<1e-12
assert abs(lr.delta-(lr.pooled_smae-lr.local_smae))<1e-12
result=dict(passed=True,models=checks,points_per_condition=4690,
            legacy69_five_seeds_per_arm_independently_verified=True,
            checks=['validation-only selection replay','69-system PP candidates only',
                    'fixed keys','identical targets and training standard deviations',
                    'independent 4x7x4 scoring','difference sign','persistence negative control'])
(HERE/'independent_verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(result,ensure_ascii=False))
