"""Loaders for the paper's Korean test predictions (4,690 fixed keys). Mirrors weather_lag_20261209/compare.py."""
import json
from pathlib import Path
import pandas as pd
P = Path(__file__).resolve().parents[1]; WL = P / 'weather_lag_20261209'
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
MODELS = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
keys = pd.read_csv(P / 'korea_six_models_20261123/summary/fixed_test_keys.csv', parse_dates=['date'])[KEY]
assert len(keys) == 4690
SRC = {'reference': P / 'korea_six_models_20261123', 'nopeak': P / 'matched_protocol_20261205/arms/nopeak',
       'korea_only': P / 'nopretrain_korea_only_20261206'}
def _rows(lock): return lock['selections'] if isinstance(lock, dict) else lock
SEL = {a: _rows(json.loads((s / 'selection_locked.json').read_text())) for a, s in SRC.items()}

def ensemble(paths, fold):
    ds = [pd.read_csv(p, parse_dates=['date', 'origin']) for p in paths]
    a = pd.concat([d[d.split == 'test'] for d in ds])
    assert (a.groupby(KEY).size() == len(paths)).all()
    e = a.groupby(KEY, as_index=False).agg(origin=('origin', 'first'), y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
    e = keys[keys.fold == fold].merge(e, on=KEY, how='left', validate='one_to_one')
    assert e.y_pred.notna().all()
    return e

def system(arm, model='PP-Former', cond='paper'):
    base = SRC[arm] if cond == 'paper' else WL / 'arms' / f'{arm}_{cond}'
    parts = []
    for f in ['F2', 'F3', 'F4', 'F5']:
        mem = next(r['members'] for r in SEL[arm] if r['model'] == model and r['fold'] == f)
        parts.append(ensemble([base / 'jobs' / m / 'predictions.csv' for m in mem], f))
    d = pd.concat(parts, ignore_index=True)
    return d.assign(ae=(d.y_pred - d.y_true).abs() / d.sd, season=d.fold)

def persistence():
    p = pd.read_csv(P / 'l5_final_models_20261205/paired_predictions.csv', parse_dates=['date'])
    p['origin'] = p.date - pd.to_timedelta(7 * p.horizon, 'D')
    p = keys.merge(p[p.model == 'Persistence'][KEY + ['origin', 'y_true', 'y_pred', 'sd']], on=KEY, validate='one_to_one')
    return p.assign(ae=(p.y_pred - p.y_true).abs() / p.sd, season=p.fold)

def phases():
    c = pd.read_csv(P / 'matched_protocol_20261205/summary/phase_context.csv', parse_dates=['date'])
    return c[KEY + ['phase_0.33', 'phase_0.50', 'phase_0.67']]
