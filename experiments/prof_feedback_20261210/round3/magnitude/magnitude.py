"""Magnitude evidence, recomputed on completed-week (lagw) predictions + statistical baselines (2026-12-11).

Methods (12): 6 neural models re-run with weather limited to the last completed week
(round2/analysis/results/lagw_predictions_*.csv.gz, raw ensemble means, no calibration multiplier = Table 2 setting)
+ 6 baselines (round2/baselines/results/baseline_points.csv.gz, Korea, 1-week delay):
Persistence, Seasonal naive, Climatology (historical mean), AR (log), Seasonal AR, Analog.
Keys: 4,690 fixed Korean test points (F2-F5 = 2022-23..2025-26, 7 ages, h=1-4).
Error unit: |pred - obs| / training SD. Macro = mean over seasons of mean over (age, horizon) cells (bootlib.macro).

Items
1/3  high-incidence target weeks: (a) obs >= test-period q90 per fold x age (previous 536-point definition),
     (b) obs >= training q90 (train_quantiles.csv). sMAE overall + by horizon, ranks, PP-Former vs runner-up paired CI.
2/5  28 season x age peaks: h-week forecast issued h weeks before the observed peak; error, ratio;
     paired bootstrap over the 28 peaks (2,000 reps) PP-Former vs runner-up and vs Persistence.
4    PP-Former - AR(log) overall sMAE, paired block bootstrap.
6    item-1 CIs with 4/8-week blocks, moving (mbb) and circular (cbb).
7    origin-time high activity: last available ILI (= persistence forecast, y(origin-1)) >= training q90;
     and origin-causal growth phase (phase_0.50 == rising).
8    mean signed error (SD units) in high (target >= train q90) and low (target < train q50) activity.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; R = H.parents[1]; sys.path.insert(0, str(R))
import bootlib as BL, korea_preds as K

KEY = K.KEY
NEURAL = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
BASE = ['Persistence', 'Seasonal naive', 'Climatology', 'AR (log)', 'Seasonal AR', 'Analog']
ALL = NEURAL + BASE
REPS = 2000

# ---------------- load
parts = []
for m in NEURAL:
    d = pd.read_csv(R / f'round2/analysis/results/lagw_predictions_{m}.csv.gz', parse_dates=['date', 'origin'])
    d = d[d.split == 'test']; parts.append(d.assign(model=m))
b = pd.read_csv(R / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'])
b = b[(b.region == 'Korea') & (b.split == 'test')].rename(columns={'method': 'model'})
parts.append(b)
cols = KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']
P = pd.concat([p[cols] for p in parts], ignore_index=True)
keys = K.keys.copy(); keys['date'] = pd.to_datetime(keys.date)
P = keys.merge(P, on=KEY, how='left')
cnt = P.groupby('model').size(); assert (cnt == 4690).all() and set(cnt.index) == set(ALL), cnt
assert P.y_pred.notna().all()
# observation and SD must agree across methods
chk = P.groupby(KEY).agg(a=('y_true', 'nunique'), s=('sd', lambda x: x.max() - x.min()))
assert (chk.a == 1).all() and (chk.s < 1e-9).all()
P['err'] = (P.y_pred - P.y_true).abs() / P.sd
P['signed'] = (P.y_pred - P.y_true) / P.sd
P['season'] = P.fold

q = pd.read_csv(H / 'train_quantiles.csv')
P = P.merge(q[['fold', 'age_group', 'q90', 'q50', 'sd']].rename(columns={'sd': 'sd_train'}), on=['fold', 'age_group'])
assert (np.abs(P.sd - P.sd_train) < 1e-6).all()
qt = P[P.model == 'PP-Former'].groupby(['fold', 'age_group']).y_true.quantile(.9).rename('q90_test')
P = P.join(qt, on=['fold', 'age_group'])
last = P[P.model == 'Persistence'].set_index(KEY).y_pred.rename('last_obs')   # y(origin-1)
P = P.join(last, on=KEY)
ph = K.phases(); ph['date'] = pd.to_datetime(ph.date)
P = P.merge(ph[KEY + ['phase_0.50']], on=KEY, how='left'); assert P['phase_0.50'].notna().all()

W = P.pivot_table(index=KEY + ['origin', 'season', 'y_true', 'q90', 'q50', 'q90_test', 'last_obs', 'phase_0.50'],
                  columns='model', values='err').reset_index()
S = P.pivot_table(index=KEY, columns='model', values='signed').reset_index()
W.columns.name = None; S.columns.name = None

SUBSETS = {
    'all': W.y_true.notna(),
    'high_target_testq90': W.y_true >= W.q90_test,
    'high_target_trainq90': W.y_true >= W.q90,
    'origin_last_obs_trainq90': W.last_obs >= W.q90,
    'origin_rising_phase': W['phase_0.50'] == 'rising',
}

def table(mask, h=None):
    d = W[mask] if h is None else W[mask & (W.horizon == h)]
    s = pd.Series({m: BL.macro(d, m) for m in ALL}).sort_values()
    return s

rank_rows = []
for sub, mask in SUBSETS.items():
    for h in [None, 1, 2, 3, 4]:
        s = table(mask, h)
        for m, v in s.items():
            rank_rows.append(dict(subset=sub, horizon='all' if h is None else h, model=m, smae=v,
                                  rank12=int(s.rank(method='min')[m]),
                                  rank6_neural=(int(s[NEURAL].rank(method='min')[m]) if m in NEURAL else np.nan),
                                  n_points=int(mask.sum() if h is None else (mask & (W.horizon == h)).sum())))
RK = pd.DataFrame(rank_rows); RK.to_csv(H / 'ranks_by_subset.csv', index=False)

# ---------------- paired CIs (items 1, 4, 6, 7)
def contrast_ci(mask, a, bm, label):
    d = W[mask].copy(); d['diff'] = d[bm] - d[a]          # positive = a (PP-Former) better
    est = BL.macro(d, 'diff')
    out = []
    for kind in ['mbb', 'cbb']:
        for blk in [4, 8]:
            dr = BL.boot(d, {'x': ('diff', None)}, blk, REPS, seed=11, kind=kind)
            out.append(BL.summarize(label, est, *dr['x'], dict(block_weeks=blk, kind=kind, n_points=len(d))))
    return out

ci = []
for sub, mask in SUBSETS.items():
    s = table(mask)
    runner = [m for m in s.index if m != 'PP-Former'][0]
    comps = {runner, 'Persistence', 'AR (log)'}
    for c in sorted(comps):
        tag = 'runner-up' if c == runner else ''
        for r in contrast_ci(mask, 'PP-Former', c, f'{c} - PP-Former'):
            r.update(subset=sub, comparator=c, role=tag.strip()); ci.append(r)
CI = pd.DataFrame(ci); CI.to_csv(H / 'paired_ci.csv', index=False)

# ---------------- item 8: signed error
Sx = S.merge(W[KEY + ['y_true', 'q90', 'q50', 'season']], on=KEY)
bias = []
for name, mk in [('high_target_trainq90', Sx.y_true >= Sx.q90), ('low_target_below_trainq50', Sx.y_true < Sx.q50),
                 ('all', Sx.y_true.notna())]:
    d = Sx[mk]
    for m in ALL:
        d2 = d.rename(columns={m: '_v'})
        bias.append(dict(subset=name, model=m, mean_signed_sd=BL.macro(d2, '_v'), n_points=len(d),
                         share_over=float((d[m] > 0).mean())))
BI = pd.DataFrame(bias); BI.to_csv(H / 'signed_error.csv', index=False)

# ---------------- items 2, 5: 28 peaks
obs = W[W.horizon == 1][['fold', 'age_group', 'date', 'y_true']]
peaks = obs.loc[obs.groupby(['fold', 'age_group']).y_true.idxmax()].rename(columns={'date': 'peak_week', 'y_true': 'obs_peak'})
pk = P.merge(peaks, left_on=['fold', 'age_group', 'date'], right_on=['fold', 'age_group', 'peak_week'])
pk = pk.assign(ratio=pk.y_pred / pk.obs_peak)
assert pk.groupby(['model', 'horizon']).size().eq(28).all(), pk.groupby(['model', 'horizon']).size()
pk[['fold', 'age_group', 'peak_week', 'obs_peak', 'model', 'horizon', 'y_pred', 'err', 'signed', 'ratio']].to_csv(H / 'peaks_by_cell.csv', index=False)
PS = pk.groupby(['model', 'horizon']).agg(err=('err', 'mean'), ratio=('ratio', 'mean'), signed=('signed', 'mean')).reset_index()
PS['rank12'] = PS.groupby('horizon').err.rank(method='min')
PS.to_csv(H / 'peaks_summary.csv', index=False)
# per season ranks
PSS = pk.groupby(['fold', 'model', 'horizon']).err.mean().reset_index()
PSS['rank12'] = PSS.groupby(['fold', 'horizon']).err.rank(method='min')
PSS.to_csv(H / 'peaks_by_season.csv', index=False)

pv = pk.pivot_table(index=['fold', 'age_group', 'horizon'], columns='model', values='err')
rng = np.random.default_rng(5)
peak_ci = []
ids = pv.reset_index()[['fold', 'age_group']].drop_duplicates().reset_index(drop=True)   # 28 peaks
for hz in ['1-4', 1, 2, 3, 4]:
    x = pv if hz == '1-4' else pv.xs(hz, level='horizon', drop_level=False)
    per = x.groupby(level=['fold', 'age_group']).mean()      # peak-level mean over horizons
    per = per.loc[list(map(tuple, ids.values))]
    means = per.mean().sort_values()
    runner = [m for m in means.index if m != 'PP-Former'][0]
    for c in sorted({runner, 'Persistence', 'AR (log)'}):
        dv = (per[c] - per['PP-Former']).to_numpy()
        # (i) iid over 28 peaks; (ii) stratified by season (resample ages within season)
        bi = dv[rng.integers(0, 28, (REPS, 28))].mean(1)
        fold_idx = per.index.get_level_values(0).to_numpy()
        st = np.zeros(REPS)
        for f in np.unique(fold_idx):
            g = dv[fold_idx == f]; st += g[rng.integers(0, len(g), (REPS, len(g)))].mean(1)
        st /= len(np.unique(fold_idx))
        tag = 'runner-up' if c == runner else ''
        peak_ci.append(dict(horizon=hz, comparator=c, role=tag.strip(), estimate=dv.mean(),
                            iid_lo=np.quantile(bi, .025), iid_hi=np.quantile(bi, .975),
                            strat_lo=np.quantile(st, .025), strat_hi=np.quantile(st, .975),
                            pp_rank12=int(means.rank(method='min')['PP-Former'])))
PC = pd.DataFrame(peak_ci); PC.to_csv(H / 'peaks_paired_ci.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(RK[(RK.horizon == 'all')].pivot(index='model', columns='subset', values='smae').round(3))
print(RK[RK.model == 'PP-Former'][['subset', 'horizon', 'smae', 'rank12', 'rank6_neural', 'n_points']].to_string(index=False))
print(CI[CI.block_weeks == 4][CI.kind == 'mbb'][['subset', 'comparator', 'role', 'estimate', 'lower95', 'upper95', 'ci_excludes_0', 'n_points']].round(4).to_string(index=False))
print(PS.pivot(index='model', columns='horizon', values='err').round(2))
print(PC.round(3).to_string(index=False))
print(BI.pivot(index='model', columns='subset', values='mean_signed_sd').round(3))
