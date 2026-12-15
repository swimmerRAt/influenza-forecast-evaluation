"""Epidemiological / statistical baselines for Korea (F2-F5, 4,690 keys) and 5 external regions (2 test seasons).
Information set at origin t = ILI up to week t-1 (gaps carried forward) (the paper's 1-week publication delay); target y[t+h], h=1..4,
so every method forecasts h+1 steps beyond its last observation. Fitting data = all usable weeks of earlier
seasons (train+validation+calibration, never a test season; external: data before the 2024 season for both test seasons, as for the neural models); nothing is tuned on test data.
  Persistence          y[t-1]
  Seasonal naive       y[target - 52 weeks] (climatology if missing)
  Climatology          mean of y at the same ISO week over earlier seasons (historical average)
  AR (log)             AR(p) on log(1+y), p in 1..6 by AIC, OLS, iterated forecast
  Seasonal AR          same on the anomaly log(1+y) - climatology(log), i.e. AR around the seasonal mean curve
  Analog (Viboud)      method of analogues: 10 nearest 4-week log trajectories in earlier seasons, mean future increment
Scores: macro sMAE with the paper's training SD (from the stored prediction files)."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, korea_preds as K
OUT = H / 'results'; OUT.mkdir(exist_ok=True)
DELAY = int(sys.argv[1]) if len(sys.argv) > 1 else 1      # publication delay in weeks (2 = fixed 2-week experiment)
SUFFIX = '' if DELAY == 1 else f'_d{DELAY}'
METHODS = ['Persistence', 'Seasonal naive', 'Climatology', 'AR (log)', 'Seasonal AR', 'Analog']
def week_of(d): w = d.dt.isocalendar().week.astype(int); return np.minimum(w.to_numpy(), 52)
def forecasts(ser, usable, origins, horizons, test_start, delay=1):
    """ser: pd.Series indexed by weekly date. Returns dict method -> array aligned with (origins, horizons)."""
    ser = ser.asfreq('7D'); usable = usable.reindex(ser.index).fillna(False).astype(bool)
    y = ser.where(usable); z = np.log1p(y)
    wk = pd.Series(week_of(pd.Series(ser.index)), index=ser.index)
    hist = ser.index < test_start
    clim = y[hist].groupby(wk[hist]).mean(); climz = z[hist].groupby(wk[hist]).mean()
    clim = clim.reindex(range(1, 53)).interpolate(limit_direction='both'); climz = climz.reindex(range(1, 53)).interpolate(limit_direction='both')
    an = z - wk.map(climz)
    def fit_ar(x):
        best = None
        for p in range(1, 7):
            M = pd.concat([x.shift(i) for i in range(p + 1)], axis=1)[hist].dropna().to_numpy()
            if len(M) < 30: continue
            Xd = np.c_[np.ones(len(M)), M[:, 1:]]; b, *_ = np.linalg.lstsq(Xd, M[:, 0], rcond=None)
            rss = ((M[:, 0] - Xd @ b) ** 2).sum(); aic = len(M) * np.log(rss / len(M)) + 2 * (p + 1)
            if best is None or aic < best[0]: best = (aic, p, b)
        return best[1], best[2]
    ar = {'AR (log)': (z, fit_ar(z)), 'Seasonal AR': (an, fit_ar(an))}
    # analog library
    m = 4; zh = z.where(hist)
    lib = []
    idx = list(ser.index)
    for i in range(m - 1, len(idx) - 6):
        w_ = zh.iloc[i - m + 1:i + 1].to_numpy()
        if np.isfinite(w_).all(): lib.append((i, w_))
    L = np.array([w_ for _, w_ in lib]); Li = np.array([i for i, _ in lib])
    zarr = zh.to_numpy()
    yf = y.ffill(); zf_ = np.log1p(yf); anf = zf_ - wk.map(climz)
    inp = {'AR (log)': zf_, 'Seasonal AR': anf}
    out = {k: [] for k in METHODS}
    pos = {d: i for i, d in enumerate(idx)}
    for o, h in zip(origins, horizons):
        last = o - pd.Timedelta(days=7 * delay); tgt = o + pd.Timedelta(days=7 * h); k = h + delay
        il = pos[last]
        out['Persistence'].append(yf.iloc[il])
        sn = tgt - pd.Timedelta(weeks=52)
        v = y.get(sn, np.nan); out['Seasonal naive'].append(v if np.isfinite(v) else clim[min(tgt.isocalendar().week, 52)])
        out['Climatology'].append(clim[min(tgt.isocalendar().week, 52)])
        for name, (x, (p, b)) in ar.items():
            hx = list(inp[name].iloc[il - p + 1:il + 1].to_numpy())
            if not np.isfinite(hx).all(): out[name].append(np.nan); continue
            for _ in range(k): hx.append(b[0] + np.dot(b[1:], hx[::-1][:p]))
            zf = hx[-1] + (0 if name == 'AR (log)' else climz[min(tgt.isocalendar().week, 52)])
            out[name].append(np.expm1(zf))
        cur = zf_.iloc[il - m + 1:il + 1].to_numpy()
        ok = np.isfinite(zarr[np.clip(Li + k, 0, len(zarr) - 1)]) & (Li + k < len(zarr))
        if np.isfinite(cur).all() and ok.sum() >= 10:
            dist = ((L[ok] - L[ok][:, -1:] - (cur - cur[-1])) ** 2).sum(1) + (L[ok][:, -1] - cur[-1]) ** 2
            nn = np.argsort(dist)[:10]; ii = Li[ok][nn]
            out['Analog'].append(np.expm1(cur[-1] + np.mean(zarr[ii + k] - zarr[ii])))
        else: out['Analog'].append(yf.iloc[il])   # too few analogs: persistence
    return {k: np.maximum(np.array(v, float), 0) for k, v in out.items()}
rows = []
# ---------------- Korea
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date'])
pers = K.persistence()
TEST0 = {'F2': 2022, 'F3': 2023, 'F4': 2024, 'F5': 2025}
for f, s in TEST0.items():
    kk = pers[pers.fold == f]
    for a, g in kk.groupby('age_group'):
        pa = panel[panel.age_group == a].set_index('date').sort_index()
        usable = pa.observed.astype(bool) & ~pa.covid_masked.astype(bool)
        start = pa[pa.season == s].index.min()
        fc = forecasts(pa.ili, usable, g.origin, g.horizon, start, DELAY)
        for mth, v in fc.items():
            rows.append(g[K.KEY + ['origin', 'y_true', 'sd']].assign(region='Korea', method=mth, y_pred=v))
# ---------------- external
ext = pd.read_csv(P / 'external_six_models_20261123/summary/test_predictions.csv', parse_dates=['date', 'origin'])
ek = ext[ext.model == 'PP-Former'][['fold', 'split', 'age_group', 'horizon', 'date', 'season', 'origin', 'y_true', 'sd']]
for code, gk in ek.groupby('fold'):
    pan = pd.read_csv(P / f'external_six_models_20261123/inputs/{code}/kr_weekly_panel.csv', parse_dates=['date'])
    if 'primary_series' in pan: pan = pan[pan.primary_series.astype(bool)]
    for a, g in gk.groupby('age_group'):
        pa = pan[pan.age_group == a].set_index('date').sort_index()
        usable = pa.ili.notna() & ~((pa.index >= '2020-03-30') & (pa.index <= '2022-06-05'))   # COVID rule of the protocol
        start = pa[pa.season == 2024].index.min()      # same data cutoff as the neural models (fixed for both test seasons)
        for s, gs in g.groupby('season'):
            fc = forecasts(pa.ili, usable, gs.origin, gs.horizon, start, DELAY)
            for mth, v in fc.items():
                rows.append(gs.assign(region=code, method=mth, y_pred=v))
d = pd.concat(rows, ignore_index=True)
d['season'] = d.season.fillna(d.fold) if 'season' in d else d.fold
d.loc[d.region == 'Korea', 'season'] = d.loc[d.region == 'Korea', 'fold']
d['ae'] = (d.y_pred - d.y_true).abs() / d.sd
print('missing forecasts:', d.groupby(['region', 'method']).y_pred.apply(lambda v: v.isna().sum()).loc[lambda v: v > 0].to_dict())
d.to_csv(OUT / f'baseline_points{SUFFIX}.csv.gz', index=False)
