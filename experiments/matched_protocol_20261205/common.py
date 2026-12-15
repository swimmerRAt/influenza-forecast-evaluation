import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT/'korea_six_models_20261123'
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
FOLDS = ['F2', 'F3', 'F4', 'F5']
MODELS = ['PP-Former', 'PatchTST']
VARIANTS = ['noanchor', 'nopeak', 'singlescale', 'nopretrain', 'random', 'level']

def now():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def js(path):
    return json.loads(Path(path).read_text())

def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)+'\n')
    tmp.replace(path)

def score(d):
    e = (d.y_pred-d.y_true).abs()/d.sd
    return float(d.assign(error=e).groupby(['fold','age_group','horizon']).error.mean().groupby('fold').mean().mean())

def ensemble(paths, split=None):
    data = []
    ref = None
    for path in paths:
        d = pd.read_csv(path)
        if split is not None: d = d[d.split.eq(split)]
        d = d.sort_values(KEY).reset_index(drop=True)
        assert not d.duplicated(KEY).any()
        if ref is None: ref = d
        else:
            pd.testing.assert_frame_equal(d[KEY], ref[KEY])
            np.testing.assert_allclose(d[['y_true','sd']], ref[['y_true','sd']], atol=1e-10, rtol=0)
        data.append(d.y_pred.to_numpy())
    out = ref.copy(); out['y_pred'] = np.mean(data, axis=0)
    return out

def original_job(job_id):
    return js(SOURCE/'jobs'/job_id/'complete.json')['job']

def verify_baseline(pred):
    old = pd.read_csv(SOURCE/'summary/test_predictions.csv')
    for model, d in pred[pred.split.eq('test')].groupby('model'):
        a=d.sort_values(KEY).reset_index(drop=True)
        b=old[old.model.eq(model)].sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(a[KEY],b[KEY])
        np.testing.assert_allclose(a[['y_true','sd','y_pred']],b[['y_true','sd','y_pred']],rtol=0,atol=1e-10)

def final_predictions():
    out=[]
    for s in js(SOURCE/'selection_locked.json')['selections']:
        if s['model'] not in MODELS: continue
        paths=[]
        for job_id in s['members']:
            p=SOURCE/'jobs'/job_id
            assert sha(p/'predictions.csv') == js(p/'evaluation_complete.json')['sha256']
            paths.append(p/'predictions.csv')
        d=ensemble(paths);d['model']=s['model'];d['members']=len(paths);out.append(d)
    d=pd.concat(out,ignore_index=True);verify_baseline(d)
    return d
