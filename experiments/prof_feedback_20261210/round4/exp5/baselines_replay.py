"""Round 4 / Exp 5: statistical baselines (A7.1 / round2 baselines.py, unchanged fitting rules) under each replay information set.
For every (origin, horizon) the information set is (cutoff week c, ILI history values for weeks <= c):
  B        c = origin - 1 week, final panel values                       (paper assumption; must reproduce round2 points)
  C/C_same c = latest week printed in a bulletin/report released before (on) the Thursday issue date, final values
  D/D_same same c, values as printed in the latest eligible release (as-of / first-release vintage)
Each method forecasts k = (target - c)/7 steps beyond its last observation (k = h + 1 under B, h + 2 under a 2-week real lag).
Fitting data are unchanged from round2: final values of all usable weeks before the test-season start (Korea F4: 2024-25;
England: before the 2024-25 season for both test seasons). Seasonal naive (target - 52 weeks) and historical seasonal mean
use only weeks a year or more old, so they are identical in every arm; weather and detection rate are not inputs of any
baseline, so the *_wlag and *_dr arms equal the corresponding ILI arm (D_dr_wlag = D, D_dr_same = D_same)."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
OUT = H / 'results'
METHODS = ['Persistence', 'Seasonal naive', 'Climatology', 'AR (log)', 'Seasonal AR', 'Analog']
LABEL = {'Seasonal naive': 'Seasonal Naive', 'Climatology': 'Historical Seasonal Mean', 'AR (log)': 'Log-scale AR'}
def wk52(ts): return min(pd.Timestamp(ts).isocalendar().week, 52)

class Fitted:
    """round2 baselines.forecasts(), split into a fit step and a per-key forecast from an arbitrary information set."""
    def __init__(self, ser, usable, test_start):
        ser = ser.asfreq('7D'); usable = usable.reindex(ser.index).fillna(False).astype(bool)
        y = ser.where(usable); z = np.log1p(y)
        wk = pd.Series(np.minimum(pd.Series(ser.index).dt.isocalendar().week.astype(int).to_numpy(), 52), index=ser.index)
        hist = ser.index < test_start
        self.clim = y[hist].groupby(wk[hist]).mean().reindex(range(1, 53)).interpolate(limit_direction='both')
        self.climz = z[hist].groupby(wk[hist]).mean().reindex(range(1, 53)).interpolate(limit_direction='both')
        an = z - wk.map(self.climz)
        def fit_ar(x):
            best = None
            for p in range(1, 7):
                M = pd.concat([x.shift(i) for i in range(p + 1)], axis=1)[hist].dropna().to_numpy()
                if len(M) < 30: continue
                Xd = np.c_[np.ones(len(M)), M[:, 1:]]; b, *_ = np.linalg.lstsq(Xd, M[:, 0], rcond=None)
                rss = ((M[:, 0] - Xd @ b) ** 2).sum(); aic = len(M) * np.log(rss / len(M)) + 2 * (p + 1)
                if best is None or aic < best[0]: best = (aic, p, b)
            return best[1], best[2]
        self.ar = {'AR (log)': fit_ar(z), 'Seasonal AR': fit_ar(an)}
        m = 4; zh = z.where(hist); idx = list(ser.index); lib = []
        for i in range(m - 1, len(idx) - 6):
            w_ = zh.iloc[i - m + 1:i + 1].to_numpy()
            if np.isfinite(w_).all(): lib.append((i, w_))
        self.L = np.array([w_ for _, w_ in lib]); self.Li = np.array([i for i, _ in lib]); self.zarr = zh.to_numpy()
        self.y = y; self.yf = y.ffill(); self.index = ser.index; self.wk = wk
    def forecast(self, origin, h, cutoff, hist_vals):
        """hist_vals: pd.Series of ILI for weeks <= cutoff (the information set); forward-filled over gaps."""
        tgt = origin + pd.Timedelta(days=7 * h); k = int(round((tgt - cutoff).days / 7))
        hv = hist_vals.reindex(self.index[self.index <= cutoff]).ffill()
        zf_ = np.log1p(hv); anf = zf_ - self.wk.reindex(hv.index).map(self.climz)
        out = {'Persistence': hv.iloc[-1]}
        sn = tgt - pd.Timedelta(weeks=52); v = self.y.get(sn, np.nan)
        out['Seasonal naive'] = v if np.isfinite(v) else self.clim[wk52(tgt)]
        out['Climatology'] = self.clim[wk52(tgt)]
        for name, inp in [('AR (log)', zf_), ('Seasonal AR', anf)]:
            p, b = self.ar[name]; hx = list(inp.iloc[-p:].to_numpy())
            if not np.isfinite(hx).all(): out[name] = np.nan; continue
            for _ in range(k): hx.append(b[0] + np.dot(b[1:], hx[::-1][:p]))
            out[name] = np.expm1(hx[-1] + (0 if name == 'AR (log)' else self.climz[wk52(tgt)]))
        cur = zf_.iloc[-4:].to_numpy(); z = self.zarr; Li = self.Li
        ok = np.isfinite(z[np.clip(Li + k, 0, len(z) - 1)]) & (Li + k < len(z))
        if np.isfinite(cur).all() and ok.sum() >= 10:
            dist = ((self.L[ok] - self.L[ok][:, -1:] - (cur - cur[-1])) ** 2).sum(1) + (self.L[ok][:, -1] - cur[-1]) ** 2
            ii = Li[ok][np.argsort(dist)[:10]]
            out['Analog'] = np.expm1(cur[-1] + np.mean(z[ii + k] - z[ii]))
        else: out['Analog'] = hv.iloc[-1]
        return {m: max(float(out[m]), 0.0) for m in METHODS}

W = pd.Timedelta(weeks=1); rows = []
# ------------------------------------------------------------------ Korea (F4, 24 origins x 7 ages x 4 horizons)
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date'])
vint = pd.read_csv(P / 'kdca_replay_20261120/results/ili_vintages.csv', parse_dates=['date', 'posted_date']).sort_values(['posted_date', 'issue'])
av = pd.read_csv(R / 'exp3/results/origin_availability.csv', parse_dates=['origin', 'latest_week'])
tmpl = pd.read_csv(R / 'exp3/results/ensemble_predictions.csv', parse_dates=['origin', 'date'])
tmpl = tmpl[(tmpl.arm == 'B') & (tmpl.model == 'PP-Former')][['age_group', 'origin', 'horizon', 'date', 'y_true', 'sd']]
for age, g in tmpl.groupby('age_group'):
    pa = panel[panel.age_group == age].set_index('date').sort_index()
    usable = pa.observed.astype(bool) & ~pa.covid_masked.astype(bool)
    F = Fitted(pa.ili, usable, pa[pa.season == 2024].index.min())
    va = vint[vint.age_group == age]
    for arm in ['B', 'C', 'D', 'C_same', 'D_same']:
        for r in g.itertuples():
            if arm == 'B': c = r.origin - W; hv = F.yf[F.yf.index <= c]
            else:
                same = arm.endswith('same')
                c = av[(av.age_group == age) & (av.origin == r.origin) & (av.boundary == ('same_day' if same else 'strict'))].latest_week.iloc[0]
                if arm.startswith('C'): hv = F.yf[F.yf.index <= c]
                else:
                    e = va[va.posted_date.le(r.origin + pd.Timedelta(days=3)) if same else va.posted_date.lt(r.origin + pd.Timedelta(days=3))]
                    known = e.drop_duplicates('date', keep='last').set_index('date').ili
                    known = known[known.index <= c]
                    hv = F.yf[F.yf.index <= c].copy(); hv.loc[known.index] = known.values   # older weeks never re-printed: final values
                    assert known.index.max() == c
            fc = F.forecast(r.origin, r.horizon, c, hv)
            for m, v in fc.items():
                rows.append(dict(region='Korea', arm=arm, model=m, age_group=age, origin=r.origin, horizon=r.horizon, date=r.date,
                                 season='F4', y_true=r.y_true, sd=r.sd, y_pred=v, cutoff=c))
kor = pd.DataFrame(rows)
# verify B against round2 baseline points
b2 = pd.read_csv(R / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'], low_memory=False)
b2 = b2[(b2.region == 'Korea') & (b2.fold == 'F4') & (b2.split == 'test')]
mg = kor[kor.arm == 'B'].merge(b2.rename(columns={'method': 'model'})[['model', 'age_group', 'horizon', 'date', 'y_pred']],
                               on=['model', 'age_group', 'horizon', 'date'], suffixes=('', '_r2'), validate='one_to_one')
assert len(mg) == 672 * 6, len(mg)
print('Korea B vs round2 max |diff| by model:', mg.assign(d=(mg.y_pred - mg.y_pred_r2).abs()).groupby('model').d.max().to_dict())
assert (mg.y_pred - mg.y_pred_r2).abs().max() < 1e-8
# ------------------------------------------------------------------ England (UK RCGP ILI, 104 origins x 4 horizons, 2 seasons)
rows = []
EX = P / 'external_six_models_20261123'
pan = pd.read_csv(EX / 'inputs/UK/kr_weekly_panel.csv', parse_dates=['date'])
if 'primary_series' in pan: pan = pan[pan.primary_series.astype(bool)]
pa = pan[pan.age_group == 'total'].set_index('date').sort_index()
usable = pa.ili.notna() & ~((pa.index >= '2020-03-30') & (pa.index <= '2022-06-05'))
F = Fitted(pa.ili, usable, pa[pa.season == 2024].index.min())
uv = pd.read_csv(R / 'exp3/results/uk_vintages.csv', parse_dates=['release_date', 'date']).sort_values(['release_date', 'file'])
uav = pd.read_csv(R / 'exp3/results/uk_origin_availability.csv', parse_dates=['origin', 'latest_week'])
ut = pd.read_csv(R / 'exp3/results/uk_ensemble_predictions.csv', parse_dates=['origin', 'date'])
ut = ut[(ut.arm == 'B') & (ut.model == 'PP-Former')][['origin', 'horizon', 'date', 'season', 'y_true', 'sd']]
fallback = 0
for arm in ['B', 'C', 'D', 'C_same', 'D_same']:
    for r in ut.itertuples():
        if arm == 'B': c = r.origin - W; hv = F.yf[F.yf.index <= c]
        else:
            same = arm.endswith('same'); issue = r.origin + pd.Timedelta(days=3)
            c = uav[(uav.origin == r.origin) & (uav.boundary == ('same_day' if same else 'strict'))].latest_week.iloc[0]
            hv = F.yf[F.yf.index <= c].copy()
            if arm.startswith('D'):
                e = uv[uv.release_date.le(issue) if same else uv.release_date.lt(issue)]
                known = e[e.date <= c].drop_duplicates('date', keep='last').set_index('date').ili
                known = known[known.index.isin(hv.index)]
                fallback += int((~hv.index[-6:].isin(known.index)).sum())
                hv.loc[known.index] = known.values
        fc = F.forecast(r.origin, r.horizon, c, hv)
        for m, v in fc.items():
            rows.append(dict(region='England', arm=arm, model=m, age_group='total', origin=r.origin, horizon=r.horizon, date=r.date,
                             season=r.season, y_true=r.y_true, sd=r.sd, y_pred=v, cutoff=c))
uk = pd.DataFrame(rows)
b2u = b2 = pd.read_csv(R / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'], low_memory=False)
b2u = b2u[(b2u.region == 'UK')]
mg = uk[uk.arm == 'B'].merge(b2u.rename(columns={'method': 'model'})[['model', 'horizon', 'date', 'y_pred']],
                             on=['model', 'horizon', 'date'], suffixes=('', '_r2'), validate='one_to_one')
print('England B rows matched', len(mg), 'of', (uk.arm == 'B').sum(), 'max |diff|', (mg.y_pred - mg.y_pred_r2).abs().max())
assert len(mg) == (uk.arm == 'B').sum() and (mg.y_pred - mg.y_pred_r2).abs().max() < 1e-8
print('England D: last-6-week history values not printed in any eligible report (final value used):', fallback)
pd.concat([kor, uk]).assign(model=lambda d: d.model.replace(LABEL)).to_csv(OUT / 'baseline_replay_points.csv.gz', index=False)
print('saved', len(kor), len(uk))
