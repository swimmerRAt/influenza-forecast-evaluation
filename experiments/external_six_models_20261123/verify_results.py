"""Independent completion checks: hashes, cohorts, selection and recomputed scores."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from plan import MODELS,FOLDS

ROOT=Path(__file__).resolve().parent
KEY=['fold','split','age_group','horizon','date']


def verify():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name,digest in manifest['hashes'].items():assert sha(ROOT/name)==digest,name
    complete=list((ROOT/'jobs').glob('*/complete.json'))
    assert len(complete)==560,len(complete)
    for path in complete:
        meta=json.loads(path.read_text());assert not meta['smoke']
        assert set(pd.read_csv(path.parent/'validation.csv').split)=={'val'}
        for name,digest in meta['hashes'].items():assert sha(path.parent/name)==digest,str(path)
    lock=json.loads((ROOT/'selection_locked.json').read_text())
    assert not lock['test_scoring_before_lock']
    assert len(lock['selections'])==35
    assert {(s['model'],s['fold']) for s in lock['selections']}=={(m,c) for m in MODELS for c in FOLDS}
    for ident in lock['evaluation_jobs']:
        path=ROOT/'jobs'/ident
        meta=json.loads((path/'evaluation_complete.json').read_text())
        assert sha(path/'predictions.csv')==meta['sha256']
    # Recompute each validation option directly from its original per-seed output.
    from launch import val_ensemble
    finals=json.loads((ROOT/'shortlist.json').read_text())['jobs']
    for s in lock['selections']:
        group=[j for j in finals if j['model']==s['model'] and j['fold']==s['fold']]
        options=[]
        for c in sorted({j['spec']['candidate'] for j in group}):
            js=[j for j in group if j['spec']['candidate']==c]
            options.append((val_ensemble(js),len(js),c,[j['id'] for j in js]))
        options.append((val_ensemble(group),len(group),'equal_top2',[j['id'] for j in group]))
        best=min(options)
        assert best[2]==s['choice'] and best[3]==s['members']
        np.testing.assert_allclose(best[0],s['val_smae'],rtol=1e-12)
    pred=pd.read_csv(ROOT/'summary/test_predictions.csv')
    table=pd.read_csv(ROOT/'summary/country_comparison.csv').set_index(['country','model'])
    macro=pd.read_csv(ROOT/'summary/five_country_macro.csv').set_index('model')
    assert not pred.duplicated(['model']+KEY).any()
    assert np.isfinite(pred[['y_true','y_pred','pred_cal','sd']]).all().all() and pred.sd.gt(0).all()
    counts={}
    for country in FOLDS:
        keys=pd.read_csv(ROOT/'inputs'/country/'fixed_keys.csv');keys=keys[keys.split=='test'][KEY]
        counts[country]=len(keys)
        for model in MODELS:
            g=pred[(pred.fold==country)&(pred.model==model)]
            pd.testing.assert_frame_equal(g[KEY].sort_values(KEY).reset_index(drop=True),keys.sort_values(KEY).reset_index(drop=True))
            for suffix,col in [('raw','y_pred'),('calibrated','pred_cal')]:
                errors=[]
                for season,ss in g.groupby('season'):
                    cells=[np.mean(np.abs(cell[col].to_numpy()-cell.y_true.to_numpy())/cell.sd.to_numpy()) for _,cell in ss.groupby(['age_group','horizon'])]
                    errors.append(np.mean(cells))
                np.testing.assert_allclose(np.mean(errors),table.loc[(country,model),f'smae_{suffix}'],rtol=1e-12,atol=1e-12)
    for model in MODELS:
        for col in ['smae_raw','smae_calibrated']:
            np.testing.assert_allclose(np.mean([table.loc[(c,model),col] for c in FOLDS]),macro.loc[model,col],rtol=1e-12)
    report=dict(passed=True,training_jobs=len(complete),evaluation_jobs=len(lock['evaluation_jobs']),
        country_test_keys_per_model=counts,total_predictions=len(pred),models=MODELS,
        checks=['frozen inputs and code','all trained checkpoint and prediction hashes',
                'validation-only choice reproduced','identical complete test keys',
                'country scores independently recomputed','five-country equal-weight macro recomputed'])
    report['artifacts']={p.name:sha(p) for p in (ROOT/'summary').iterdir() if p.is_file() and p.name!='verification.json'}
    (ROOT/'summary/verification.json').write_text(json.dumps(report,indent=2))
    print('FINAL VERIFICATION PASSED',counts)


if __name__=='__main__':verify()
