"""Before/after comparison for the weather-availability fix (2026-12-09).

Conditions
  paper : archived paper predictions (korea_six_models_20261123, matched nopeak, korea-only)
  nolag : same locked jobs retrained now with the paper input (weather of week t)   -> retraining-noise control
  lag   : same locked jobs retrained now with weather of the last completed week t-1
Main contrast = lag - nolag (same code, same time, same seeds); paper values shown for reference.
Scoring = paper: 4,690 fixed test keys, mean over fold x age x horizon, then folds equally weighted.
Outputs: results/*.csv and results/RESULTS_KO.md
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; P = H.parent; OUT = H / 'results'; OUT.mkdir(exist_ok=True)
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
MODELS = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
WK = pd.Timedelta(weeks=1)
keys = pd.read_csv(P / 'korea_six_models_20261123/summary/fixed_test_keys.csv', parse_dates=['date'])[KEY]
assert len(keys) == 4690


def macro(d, col='ae'):
    return float(d.groupby(['fold', 'age_group', 'horizon'])[col].mean().groupby('fold').mean().mean())


def ensemble(arm_dir, members, fold):
    ds = []
    for m in members:
        d = pd.read_csv(arm_dir / 'jobs' / m / 'predictions.csv', parse_dates=['date'])
        ds.append(d[d.split == 'test'])
    a = pd.concat(ds)
    assert (a.groupby(KEY).size() == len(members)).all()
    e = a.groupby(KEY, as_index=False).agg(y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
    e = keys[keys.fold == fold].merge(e, on=KEY, how='left', validate='one_to_one')
    assert e.y_pred.notna().all()
    return e.assign(ae=(e.y_pred - e.y_true).abs() / e.sd)


sel = json.loads((P / 'korea_six_models_20261123/selection_locked.json').read_text())['selections']
SRC = {'reference': P / 'korea_six_models_20261123', 'nopeak': P / 'matched_protocol_20261205/arms/nopeak',
       'korea_only': P / 'nopretrain_korea_only_20261206'}
LOCK = {'nopeak': json.loads((SRC['nopeak'] / 'selection_locked.json').read_text()),
        'korea_only': json.loads((SRC['korea_only'] / 'selection_locked.json').read_text())}


def arm_members(arm, model, fold):
    rows = sel if arm == 'reference' else (LOCK[arm]['selections'] if isinstance(LOCK[arm], dict) else LOCK[arm])
    return next(r['members'] for r in rows if r['model'] == model and r['fold'] == fold)


def system(arm, model, cond):
    base = SRC[arm] if cond == 'paper' else H / 'arms' / f'{arm}_{cond}'
    return pd.concat([ensemble(base, arm_members(arm, model, f), f) for f in ['F2', 'F3', 'F4', 'F5']],
                     ignore_index=True)


def persistence():
    p = pd.read_csv(P / 'l5_final_models_20261205/paired_predictions.csv', parse_dates=['date'])
    p = p[p.model == 'Persistence'][KEY + ['y_true', 'y_pred', 'sd']]
    p = keys.merge(p, on=KEY, validate='one_to_one')
    return p.assign(ae=(p.y_pred - p.y_true).abs() / p.sd)


CONDS = ['paper', 'nolag', 'lag']
pred = {}
for m in MODELS:
    for c in CONDS:
        pred[('reference', m, c)] = system('reference', m, c)
for arm in ['nopeak', 'korea_only']:
    for c in CONDS:
        pred[(arm, 'PP-Former', c)] = system(arm, 'PP-Former', c)
pers = persistence()

# ---- 1) overall sMAE (6 models + persistence) and horizon
rows = []
for m in MODELS:
    r = dict(model=m)
    for c in CONDS:
        r[c] = macro(pred[('reference', m, c)])
    rows.append(r)
rows.append(dict(model='Persistence', paper=macro(pers), nolag=macro(pers), lag=macro(pers)))
ov = pd.DataFrame(rows)
ov['lag_minus_nolag'] = ov.lag - ov.nolag
for c in CONDS:
    ov[f'rank_{c}'] = ov[c].rank(method='min').astype(int)
ov.to_csv(OUT / 'overall_smae.csv', index=False)
hz = pd.DataFrame([dict(model='PP-Former', cond=c, horizon=h, smae=macro(pred[('reference', 'PP-Former', c)].query('horizon == @h')))
                   for c in CONDS for h in [1, 2, 3, 4]])
hz.to_csv(OUT / 'pp_horizon_smae.csv', index=False)

# ---- 2) growth-phase component removal (phase_0.50 context of the paper)
ctx = pd.read_csv(P / 'matched_protocol_20261205/summary/phase_context.csv', parse_dates=['date'])[KEY + ['phase_0.50']]
ab = []
for arm, label in [('korea_only', 'Multinational training removed (Korea only)'), ('nopeak', 'Peak-preserving pooling removed')]:
    for c in CONDS:
        full = pred[('reference', 'PP-Former', c)].merge(ctx, on=KEY)
        var = pred[(arm, 'PP-Former', c)].merge(ctx, on=KEY)
        for ph in ['all', 'rising', 'stable', 'falling']:
            f = full if ph == 'all' else full[full['phase_0.50'] == ph]
            v = var if ph == 'all' else var[var['phase_0.50'] == ph]
            ab.append(dict(component=label, cond=c, phase=ph, full=macro(f), removed=macro(v), delta=macro(v) - macro(f),
                           pct=100 * (macro(v) - macro(f)) / macro(f)))
ab = pd.DataFrame(ab); ab.to_csv(OUT / 'component_removal_by_phase.csv', index=False)

# ---- 3) pre-peak magnitude error (season x age peaks, forecasts issued 1-4 weeks before)
def prepeak(d):
    rows = []
    for (f, a), g in d[d.horizon == 1].groupby(['fold', 'age_group']):
        i = g.y_true.idxmax(); Pk, yp = g.loc[i, 'date'], g.loc[i, 'y_true']
        for h in [1, 2, 3, 4]:
            z = d[(d.fold == f) & (d.age_group == a) & (d.horizon == h) & (d.date == Pk)]
            assert len(z) == 1
            rows.append(dict(fold=f, age_group=a, horizon=h, err=abs(z.y_pred.iloc[0] - yp) / z.sd.iloc[0],
                             ratio=z.y_pred.iloc[0] / yp))
    r = pd.DataFrame(rows)
    return r.groupby('horizon')[['err', 'ratio']].mean()

pp = []
for m in MODELS:
    for c in CONDS:
        x = prepeak(pred[('reference', m, c)])
        for h in [1, 2, 3, 4]:
            pp.append(dict(model=m, cond=c, horizon=h, err=x.loc[h, 'err'], ratio=x.loc[h, 'ratio']))
x = prepeak(pers)
for c in CONDS:
    for h in [1, 2, 3, 4]:
        pp.append(dict(model='Persistence', cond=c, horizon=h, err=x.loc[h, 'err'], ratio=x.loc[h, 'ratio']))
pp = pd.DataFrame(pp)
pp['rank6'] = pp[pp.model != 'Persistence'].groupby(['cond', 'horizon']).err.rank(method='min')
pp.to_csv(OUT / 'prepeak_past4.csv', index=False)

pd.set_option('display.width', 250)
print(ov.round(4).to_string(index=False))
print(hz.pivot(index='cond', columns='horizon', values='smae').round(4))
print(ab.pivot_table(index=['component', 'phase'], columns='cond', values='delta').round(4))
print(pp.pivot_table(index='model', columns=['cond', 'horizon'], values='err').round(2))
