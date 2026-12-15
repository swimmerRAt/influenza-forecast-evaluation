"""EID v30 audit - Korea, latest 12 models (completed-week weather neural predictions + 6 statistical baselines).

Sources (read-only; nothing is retrained or overwritten):
  neural  : prof_feedback_20261210/round2/analysis/results/lagw_predictions_{model}.csv.gz
            (lagw = weather limited to the last completed week; ensembles locked in lagw_selection_locked.json; raw ensemble
             mean, no calibration multiplier)
  origin-week reference : korea_six_models_20261123 (selection_locked.json) via prof_feedback_20261210/korea_preds.py
  baselines: prof_feedback_20261210/round2/baselines/results/baseline_points.csv.gz (region == Korea)
Keys: korea_six_models_20261123/summary/fixed_test_keys.csv (4,690).
sMAE: |pred-obs| / training SD (fold x age), macro = mean over seasons of mean over (age, horizon) cells.
Bootstrap: bootlib.boot (paired, resampling unit = forecast-origin week within season; all ages/horizons of one origin move
together; models share the resampled origins). 2,000 reps, blocks 4 and 8 weeks, moving (mbb) and circular (cbb).
Difference convention: PP-Former minus comparator (negative = PP-Former lower error).
Peaks: 28 observed (season x age) peaks = argmax of y_true over the h=1 test keys; for horizon h the forecast whose target is
the peak week (issued h weeks before). Peak bootstrap unit = peak (iid over 28, and season-stratified); no block structure.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PF = ROOT / 'prof_feedback_20261210'
sys.path.insert(0, str(PF))
import bootlib as BL, korea_preds as K

OUT = Path(__file__).resolve().parents[1] / 'csv'
KEY = K.KEY
NEURAL = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
BASE = ['Persistence', 'Seasonal naive', 'Climatology', 'AR (log)', 'Seasonal AR', 'Analog']
LABEL = {'Climatology': 'Historical seasonal mean', 'AR (log)': 'Log-scale AR'}
M12 = NEURAL + BASE
REPS = 2000
BOOTS = [('mbb', 4), ('mbb', 8), ('cbb', 4), ('cbb', 8)]

# ---------------------------------------------------------------- load
parts = []
for m in NEURAL:
    d = pd.read_csv(PF / f'round2/analysis/results/lagw_predictions_{m}.csv.gz', parse_dates=['date', 'origin'])
    parts.append(d[d.split == 'test'].assign(model=m))
b = pd.read_csv(PF / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'], low_memory=False)
b = b[(b.region == 'Korea') & (b.split == 'test')].rename(columns={'method': 'model'})
parts.append(b)
cols = KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']
P = pd.concat([p[cols] for p in parts], ignore_index=True)
keys = K.keys.copy()
P = keys.merge(P, on=KEY, how='left')
cnt = P.groupby('model').size()
assert (cnt == 4690).all(), cnt
assert P.y_pred.notna().all()
chk = P.groupby(KEY).agg(a=('y_true', 'nunique'), s=('sd', lambda x: x.max() - x.min()), o=('origin', 'nunique'))
assert (chk.a == 1).all() and (chk.s < 1e-9).all() and (chk.o == 1).all()
# origin = date - 7h for every key
assert ((P.date - P.origin).dt.days == 7 * P.horizon).all()
P['err'] = (P.y_pred - P.y_true).abs() / P.sd
P['season'] = P.fold

# origin-week (paper v5 / pre-lagw) neural predictions for side-by-side
ow = []
for m in NEURAL:
    s = K.system('reference', m)
    ow.append(s[KEY + ['y_pred', 'ae']].assign(model=m))
OW = pd.concat(ow)

q = pd.read_csv(PF / 'round3/magnitude/train_quantiles.csv')
W = P.pivot_table(index=KEY + ['origin', 'season', 'y_true'], columns='model', values='err').reset_index()
W.columns.name = None
W = W.merge(q[['fold', 'age_group', 'q90', 'q50']], on=['fold', 'age_group'])
qt = W.groupby(['fold', 'age_group']).y_true.quantile(.9).rename('q90_test')   # pandas default linear interpolation
W = W.join(qt, on=['fold', 'age_group'])
last = P[P.model == 'Persistence'].set_index(KEY).y_pred.rename('last_obs')
W = W.join(last, on=KEY)
ph = K.phases()
W = W.merge(ph[KEY + ['phase_0.50']], on=KEY, how='left')
assert W['phase_0.50'].notna().all() and len(W) == 4690

SUBSETS = {
    'all': W.y_true.notna(),
    'high_activity_testq90_ge': W.y_true >= W.q90_test,
    'high_activity_testq90_strict_gt': W.y_true > W.q90_test,
    'high_activity_testq90_ties': (W.y_true >= W.q90_test) & ~(W.y_true > W.q90_test),
    'high_activity_trainq90_ge': W.y_true >= W.q90,
    'origin_time_high_lastobs_ge_trainq90': W.last_obs >= W.q90,
    'growth_phase_rising': W['phase_0.50'] == 'rising',
}
ncount = {k: int(v.sum()) for k, v in SUBSETS.items()}
print('subset sizes', ncount)

# ---------------------------------------------------------------- sMAE + ranks (12 models)
rows = []
for sub, mk in SUBSETS.items():
    for h in ['all', 1, 2, 3, 4]:
        d = W[mk] if h == 'all' else W[mk & (W.horizon == h)]
        s = pd.Series({m: BL.macro(d, m) for m in M12})
        r12 = s[M12].rank(method='min')
        for m in M12:
            rows.append(dict(subset=sub, horizon=h, model=LABEL.get(m, m), model_code=m, smae=s[m],
                             rank12=(int(r12[m]) if m in M12 else np.nan), n_points=len(d),
                             weather='completed-week' if m in NEURAL else 'n/a (ILI only)'))
SM = pd.DataFrame(rows)
SM.to_csv(OUT / 'latest_12model_smae_by_subset.csv', index=False)

# origin-week vs completed-week overall sMAE for neural models
ow_rows = []
for m in NEURAL:
    o = keys.merge(OW[OW.model == m], on=KEY); o['season'] = o.fold
    ow_rows.append(dict(model=m, origin_week_smae=BL.macro(o, 'ae'), completed_week_smae=BL.macro(W, m)))
pd.DataFrame(ow_rows).to_csv(OUT / 'origin_vs_completed_week_overall_smae.csv', index=False)

# ---------------------------------------------------------------- paired comparisons PP-Former - comparator
def paired(mask, label_sub, comps, seed0):
    d = W[mask].copy()
    for c in comps: d[f'd|{c}'] = d['PP-Former'] - d[c]
    out = []
    draws = {}
    for i, (kind, blk) in enumerate(BOOTS):
        dr = BL.boot(d, {c: (f'd|{c}', None) for c in comps}, blk, REPS, seed=seed0 + i, kind=kind)
        draws[(kind, blk)] = dr
    for c in comps:
        r = dict(subset=label_sub, comparator=LABEL.get(c, c), comparator_code=c, n_points=len(d),
                 pp_smae=BL.macro(d, 'PP-Former'), comparator_smae=BL.macro(d, c), difference=BL.macro(d, f'd|{c}'))
        for (kind, blk), dr in draws.items():
            x, comp = dr[c]; v = x[np.isfinite(x)]
            tag = f'{"moving" if kind == "mbb" else "circular"}_{blk}w'
            r[f'{tag}_lower'] = float(np.quantile(v, .025)); r[f'{tag}_upper'] = float(np.quantile(v, .975))
            r[f'{tag}_excludes0'] = bool(r[f'{tag}_lower'] > 0 or r[f'{tag}_upper'] < 0)
            r[f'{tag}_complete_share'] = float(comp.mean())
            r[f'{tag}_seed'] = seed0 + BOOTS.index((kind, blk))
        out.append(r)
    return out

comps = [m for m in M12 if m != 'PP-Former']
PCrows = []
for j, (sub, mk) in enumerate(SUBSETS.items()):
    PCrows += paired(mk, sub, comps, 30000 + 10 * j)
    for h in [1, 2, 3, 4]:
        PCrows += [dict(r, horizon=h) for r in paired(mk & (W.horizon == h), sub, comps, 31000 + 10 * j + h)]
PC = pd.DataFrame(PCrows); PC['horizon'] = PC['horizon'].fillna('all')
PC.to_csv(OUT / 'latest_12model_paired_comparisons_all_subsets.csv', index=False)
PC[(PC.subset == 'all')].to_csv(OUT / 'latest_12model_paired_comparisons.csv', index=False)
PC[PC.subset.str.startswith(('high', 'origin', 'growth'))].to_csv(OUT / 'latest_high_activity_results.csv', index=False)

# ---------------------------------------------------------------- 28 peaks
obs = W[W.horizon == 1][['fold', 'age_group', 'date', 'y_true']]
assert not obs.duplicated(['fold', 'age_group', 'date']).any()
# ties at the maximum?
mx = obs.groupby(['fold', 'age_group']).y_true.transform('max')
ties = obs[obs.y_true == mx].groupby(['fold', 'age_group']).size()
peaks = obs.loc[obs.groupby(['fold', 'age_group']).y_true.idxmax()].rename(columns={'date': 'peak_week', 'y_true': 'obs_peak'})
peaks = peaks.merge(ties.rename('n_weeks_at_max'), on=['fold', 'age_group'])
peaks.to_csv(OUT / 'peak_definition_28.csv', index=False)
pk = P[P.model.isin(M12)].merge(peaks, left_on=['fold', 'age_group', 'date'], right_on=['fold', 'age_group', 'peak_week'])
assert pk.groupby(['model', 'horizon']).size().eq(28).all()
pk['ratio'] = pk.y_pred / pk.obs_peak
pk['model_label'] = pk.model.map(lambda m: LABEL.get(m, m))
pk[['fold', 'age_group', 'peak_week', 'n_weeks_at_max', 'obs_peak', 'model_label', 'horizon', 'origin', 'y_pred', 'err', 'ratio']] \
    .to_csv(OUT / 'latest_12model_peak_by_cell.csv', index=False)

S = pk.groupby(['model', 'horizon']).agg(peak_smae=('err', 'mean'), ratio_mean=('ratio', 'mean'), ratio_median=('ratio', 'median')).reset_index()
S12 = S[S.model.isin(M12)].copy()
S12['rank12'] = S12.groupby('horizon').peak_smae.rank(method='min').astype(int)
avg = pk.groupby('model').agg(peak_smae=('err', 'mean'), ratio_mean=('ratio', 'mean')).reset_index().assign(horizon='mean_1-4')
avg12 = avg[avg.model.isin(M12)].copy(); avg12['rank12'] = avg12.peak_smae.rank(method='min').astype(int)
PS = pd.concat([S12, avg12], ignore_index=True)
PS['model'] = PS.model.map(lambda m: LABEL.get(m, m))
PS['horizon'] = PS.horizon.astype(str)
PS.to_csv(OUT / 'latest_12model_peak_results.csv', index=False)

bys = pk.groupby(['fold', 'model', 'horizon']).err.mean().reset_index()
bys = bys[bys.model.isin(M12)]; bys['rank12'] = bys.groupby(['fold', 'horizon']).err.rank(method='min').astype(int)
bys['model'] = bys.model.map(lambda m: LABEL.get(m, m)); bys.to_csv(OUT / 'latest_12model_peak_by_season.csv', index=False)
bya = pk.groupby(['age_group', 'model', 'horizon']).err.mean().reset_index()
bya = bya[bya.model.isin(M12)]; bya['rank12'] = bya.groupby(['age_group', 'horizon']).err.rank(method='min').astype(int)
bya['model'] = bya.model.map(lambda m: LABEL.get(m, m)); bya.to_csv(OUT / 'latest_12model_peak_by_agegroup.csv', index=False)

# paired peak comparisons PP - comparator (11), per horizon and 1-4 mean
pv = pk.pivot_table(index=['fold', 'age_group', 'horizon'], columns='model', values='err')
ids = pv.reset_index()[['fold', 'age_group']].drop_duplicates().reset_index(drop=True)
rng = np.random.default_rng(20261211)
IIDIX = rng.integers(0, 28, (REPS, 28))
STRAT = {}
fold_of = ids.fold.to_numpy()
for f in np.unique(fold_of):
    pos = np.where(fold_of == f)[0]
    STRAT[f] = pos[rng.integers(0, len(pos), (REPS, len(pos)))]
pc = []
for hz in ['mean_1-4', 1, 2, 3, 4]:
    x = pv if hz == 'mean_1-4' else pv.xs(hz, level='horizon', drop_level=False)
    per = x.groupby(level=['fold', 'age_group']).mean().loc[list(map(tuple, ids.values))]
    for c in comps:
        dv = (per['PP-Former'] - per[c]).to_numpy()
        bi = dv[IIDIX].mean(1)
        st = np.mean([dv[STRAT[f]].mean(1) for f in STRAT], 0)
        pc.append(dict(horizon=str(hz), comparator=LABEL.get(c, c), pp_peak_smae=per['PP-Former'].mean(),
                       comparator_peak_smae=per[c].mean(), difference=dv.mean(),
                       iid_lower=np.quantile(bi, .025), iid_upper=np.quantile(bi, .975),
                       strat_lower=np.quantile(st, .025), strat_upper=np.quantile(st, .975),
                       strat_excludes0=bool(np.quantile(st, .025) > 0 or np.quantile(st, .975) < 0),
                       n_peaks=28, reps=REPS, seed=20261211))
PCP = pd.DataFrame(pc); PCP.to_csv(OUT / 'latest_12model_peak_paired.csv', index=False)

# ---------------------------------------------------------------- print
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500); pd.set_option('display.max_columns', 40)
print(SM[(SM.subset == 'all') & (SM.horizon == 'all')].sort_values('smae')[['model', 'smae', 'rank12']].to_string(index=False))
print(pd.DataFrame(ow_rows).round(4))
t = PC[(PC.subset == 'all') & (PC.horizon == 'all')]
print(t[['comparator', 'pp_smae', 'comparator_smae', 'difference', 'moving_4w_lower', 'moving_4w_upper', 'moving_8w_lower', 'moving_8w_upper',
         'circular_4w_lower', 'circular_4w_upper', 'circular_8w_lower', 'circular_8w_upper']].round(4).to_string(index=False))
print(PS.pivot(index='model', columns='horizon', values='peak_smae').round(3))
print(PS[PS.model == 'PP-Former'][['horizon', 'peak_smae', 'ratio_mean', 'rank12']].round(3))
print(PCP[PCP.comparator.isin(['Historical seasonal mean', 'Seasonal AR', 'PatchTST'])].round(3).to_string(index=False))
print('peak ties', peaks.n_weeks_at_max.value_counts().to_dict())
