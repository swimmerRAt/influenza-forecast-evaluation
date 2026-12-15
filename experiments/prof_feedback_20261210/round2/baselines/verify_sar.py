"""Independent re-implementation of the Seasonal AR baseline for one region (no shared code with baselines.py).
Also a leakage probe: test-season values after each origin's information cutoff are replaced by noise; forecasts must not change."""
import sys; import numpy as np, pandas as pd
from pathlib import Path
P = Path(__file__).resolve().parents[3]; code = sys.argv[1] if len(sys.argv) > 1 else 'UK'
pan = pd.read_csv(P / f'external_six_models_20261123/inputs/{code}/kr_weekly_panel.csv', parse_dates=['date'])
if 'primary_series' in pan: pan = pan[pan.primary_series.astype(bool)]
ext = pd.read_csv(P / 'external_six_models_20261123/summary/test_predictions.csv', parse_dates=['date', 'origin'])
keys = ext[(ext.model == 'PP-Former') & (ext.fold == code)]
cut = pan[pan.season == 2024].date.min()
def run(pa, keys):
    pa = pa.set_index('date').ili.asfreq('7D')
    cov = (pa.index >= '2020-03-30') & (pa.index <= '2022-06-05')
    z = np.log1p(pa.where(~cov)); wk = np.minimum(pa.index.isocalendar().week.to_numpy().astype(int), 52)
    h = pa.index < cut
    cz = pd.Series(z[h].to_numpy()).groupby(wk[h]).mean().reindex(range(1, 53)).interpolate(limit_direction='both')
    a = z.to_numpy() - cz.loc[wk].to_numpy()
    best = None
    for p in range(1, 7):
        X = np.column_stack([np.roll(a, i) for i in range(p + 1)])[p:]; ok = np.isfinite(X).all(1) & h[p:]
        X = X[ok]
        if len(X) < 30: continue
        D = np.column_stack([np.ones(len(X)), X[:, 1:]]); b = np.linalg.lstsq(D, X[:, 0], rcond=None)[0]
        aic = len(X) * np.log(((X[:, 0] - D @ b) ** 2).mean()) + 2 * (p + 1)
        if best is None or aic < best[0]: best = (aic, p, b)
    _, p, b = best
    af = pd.Series(np.log1p(pa.ffill()).to_numpy() - cz.loc[wk].to_numpy(), index=pa.index)
    res = []
    for r in keys.itertuples():
        last = r.origin - pd.Timedelta(days=7); hist = list(af[:last].to_numpy()[-p:])
        for _ in range(r.horizon + 1): hist.append(b[0] + sum(b[1 + i] * hist[-1 - i] for i in range(p)))
        tw = min(r.date.isocalendar()[1], 52)
        res.append(max(np.expm1(hist[-1] + cz.loc[tw]), 0))
    return np.array(res), p
keys = keys.sort_values(['age_group', 'origin', 'horizon']).reset_index(drop=True)
outs = [run(pan[pan.age_group == a], keys[keys.age_group == a]) for a in keys.age_group.unique()]
f1 = np.concatenate([o[0] for o in outs]); p = [o[1] for o in outs]
sc = (np.abs(f1 - keys.y_true.to_numpy()) / keys.sd.to_numpy())
s = pd.DataFrame(dict(season=keys.season, age=keys.age_group, h=keys.horizon, ae=sc)).groupby(['season', 'age', 'h']).ae.mean().groupby('season').mean().mean()
b = pd.read_csv(Path(__file__).parent / 'results/baseline_points.csv.gz', low_memory=False, parse_dates=['date'])
b['age_group'] = b.age_group.astype(str); keys['age_group'] = keys.age_group.astype(str)
b = b[(b.region == code) & (b.method == 'Seasonal AR')].merge(keys[['age_group', 'horizon', 'date']].assign(mine=f1), on=['age_group', 'horizon', 'date'])
print(code, 'AR order', p, 'independent sMAE', round(s, 4), 'max |diff| vs baselines.py', float((b.y_pred - b.mine).abs().max()))
# leakage probe: for a sample of origins, corrupt everything after the cutoff and recompute
rng = np.random.default_rng(0); bad = 0
for o in rng.choice(keys.origin.unique(), 6, replace=False):
    pa = pan.copy(); m = pa.date > o - pd.Timedelta(days=7)
    pa.loc[m, 'ili'] = rng.uniform(0, 100, m.sum())
    sel = (keys.origin == o).to_numpy(); k = keys[sel]
    f2 = np.concatenate([run(pa[pa.age_group == a], k[k.age_group == a])[0] for a in k.age_group.unique()]); f0 = f1[sel]
    bad += int(np.abs(f2 - f0).max() > 1e-9)
print('leakage probe: origins whose forecasts changed after corrupting post-cutoff data =', bad, '/ 6')
