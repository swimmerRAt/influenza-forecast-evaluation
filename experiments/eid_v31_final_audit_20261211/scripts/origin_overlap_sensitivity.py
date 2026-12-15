"""EID v31 final audit - validation / first-test-origin overlap sensitivity (no retraining; saved predictions only).

Pre-specified exclusion rule (fixed before any result was computed; no alternative rule is tried):
  For each fold, take the latest weekly row r_last used by ANY of the 12 models for fitting, early stopping,
  ensemble selection, calibration, scaling, pretraining or joint fine-tuning:
     - neural training rows (scaler, medians, SD, output clip)   : train_target_rows_end
     - neural validation targets (early stopping + ensemble select): val_target_rows_end
     - calibration season (not used by the raw 12-model ensembles; checked anyway): cal_target_rows_end
     - overseas pretraining / joint fine-tuning source             : pretrain_cutoff_inclusive
     - statistical baselines (baselines.py: hist = index < test-season start): test_target_rows_start - 7 days
  Under the paper's reporting assumption (P1b: ILI, detection rate and - in the completed-week condition - weather of row r
  enter the inputs of origin r + 7 days), information of row r_last is available at origin A = r_last + 7 days
  (KDCA week of row r = Sun r-1 .. Sat r+5; bulletin ~5 days after week end ~ Thu r+10 = assumed Thursday issuance of origin r+7).
  A test key (fold, age, horizon, target date) is EXCLUDED for all methods if its origin = target - 7h is < A.
  Subset definitions (high-activity q90 thresholds, growth phase, 28 peaks) are kept exactly as in the 4,690-key analysis and
  intersected with the retained keys. Bootstrap seeds are the same as in the v30 audit (30000+).
Sources: as eid_v30_audit_20261211/scripts/korea_latest12.py (completed-week weather neural predictions, round2 baselines).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PF = ROOT / 'prof_feedback_20261210'
A30 = ROOT / 'eid_v30_audit_20261211/csv'
sys.path.insert(0, str(PF))
import bootlib as BL, korea_preds as K

OUT = Path(__file__).resolve().parents[1] / 'csv'
KEY = K.KEY
NEURAL = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
BASE = ['Persistence', 'Seasonal naive', 'Climatology', 'AR (log)', 'Seasonal AR', 'Analog']
LABEL = {'Climatology': 'Historical seasonal mean', 'AR (log)': 'Log-scale AR'}
M12 = NEURAL + BASE
ALL = M12
REPS = 2000
BOOTS = [('mbb', 4), ('mbb', 8), ('cbb', 4), ('cbb', 8)]
wk = pd.Timedelta(days=7)

# ---------------------------------------------------------------- availability per fold
fc = pd.read_csv(A30 / 'fold_configuration_detail_korea.csv')
fc = fc[fc.weather.str.startswith('completed')].set_index('fold')
pc = pd.read_csv(A30 / 'pretraining_cutoff_audit.csv')
pc = pc[(pc.engine == 'Korea') & pc.weather.astype(str).str.startswith('completed')].set_index('fold')
av = []
for f in ['F2', 'F3', 'F4', 'F5']:
    comp = {
        'neural_train_last_row': pd.Timestamp(fc.loc[f, 'train_target_rows_end']),
        'neural_validation_last_target': pd.Timestamp(fc.loc[f, 'val_target_rows_end']),
        'calibration_last_target': pd.Timestamp(fc.loc[f, 'cal_target_rows_end']),
        'pretraining_joint_source_cutoff': pd.Timestamp(pc.loc[f, 'pretrain_cutoff_inclusive']),
        'baseline_fit_last_row': pd.Timestamp(fc.loc[f, 'test_target_rows_start']) - wk,
    }
    for c, r in comp.items():
        av.append(dict(fold=f, component=c, last_row_used=r.date(), assumed_available_origin=(r + wk).date(),
                       assumed_available_issue_thursday=(r + wk + pd.Timedelta(days=3)).date()))
AV = pd.DataFrame(av)
AVAIL = AV.groupby('fold').assumed_available_origin.max().map(pd.Timestamp)
AV['binding'] = AV.apply(lambda r: pd.Timestamp(r.assumed_available_origin) == AVAIL[r.fold], axis=1)

# ---------------------------------------------------------------- load (identical to v30 audit)
parts = []
for m in NEURAL:
    d = pd.read_csv(PF / f'round2/analysis/results/lagw_predictions_{m}.csv.gz', parse_dates=['date', 'origin'])
    parts.append(d[d.split == 'test'].assign(model=m))
b = pd.read_csv(PF / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'], low_memory=False)
b = b[(b.region == 'Korea') & (b.split == 'test')].rename(columns={'method': 'model'})
parts.append(b)
cols = KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']
P = pd.concat([p[cols] for p in parts], ignore_index=True)
P = K.keys.copy().merge(P, on=KEY, how='left')
assert (P.groupby('model').size() == 4690).all() and P.y_pred.notna().all()
assert ((P.date - P.origin).dt.days == 7 * P.horizon).all()
P['err'] = (P.y_pred - P.y_true).abs() / P.sd
P['season'] = P.fold
q = pd.read_csv(PF / 'round3/magnitude/train_quantiles.csv')
W = P.pivot_table(index=KEY + ['origin', 'season', 'y_true'], columns='model', values='err').reset_index()
W.columns.name = None
W = W.merge(q[['fold', 'age_group', 'q90']], on=['fold', 'age_group'])
W = W.join(W.groupby(['fold', 'age_group']).y_true.quantile(.9).rename('q90_test'), on=['fold', 'age_group'])
W = W.join(P[P.model == 'Persistence'].set_index(KEY).y_pred.rename('last_obs'), on=KEY)
W = W.merge(K.phases()[KEY + ['phase_0.50']], on=KEY, how='left')
assert len(W) == 4690 and W['phase_0.50'].notna().all()

W['avail_origin'] = W.fold.map(AVAIL)
W['excluded'] = W.origin < W.avail_origin
peaks = pd.read_csv(A30 / 'peak_definition_28.csv', parse_dates=['peak_week'])
W = W.merge(peaks[['fold', 'age_group', 'peak_week']], on=['fold', 'age_group'], how='left')
W['is_peak_key'] = W.date == W.peak_week

SUB = {
    'all': W.y_true.notna(),
    'high_activity_testq90_ge': W.y_true >= W.q90_test,
    'high_activity_testq90_strict_gt': W.y_true > W.q90_test,
    'high_activity_trainq90_ge': W.y_true >= W.q90,
    'origin_time_high_lastobs_ge_trainq90': W.last_obs >= W.q90,
    'growth_phase_rising': W['phase_0.50'] == 'rising',
    'historical_peak_keys': W.is_peak_key,
}

# excluded keys
EX = W[W.excluded].copy()
for s, m in SUB.items():
    if s != 'all': EX[f'in_{s}'] = m[W.excluded].to_numpy()
EX = EX[KEY + ['origin', 'avail_origin', 'y_true', 'phase_0.50'] + [c for c in EX.columns if c.startswith('in_')]]
EX.sort_values(['fold', 'origin', 'age_group', 'horizon']).to_csv(OUT / 'excluded_evaluation_keys.csv', index=False)

# ---------------------------------------------------------------- sMAE, ranks before/after
rows = []
for sub, mk in SUB.items():
    for h in ['all', 1, 2, 3, 4]:
        hm = mk if h == 'all' else mk & (W.horizon == h)
        for ver, vm in [('original_4690', hm), ('overlap_removed', hm & ~W.excluded)]:
            d = W[vm]
            if len(d) == 0: continue
            s = pd.Series({m: BL.macro(d, m) for m in ALL})
            r = s[M12].rank(method='min')
            for m in ALL:
                rows.append(dict(subset=sub, horizon=h, version=ver, model=LABEL.get(m, m), smae=s[m],
                                 rank12=(int(r[m]) if m in M12 else np.nan), n_points=len(d),
                                 n_origins=d[['fold', 'origin']].drop_duplicates().shape[0]))
S = pd.DataFrame(rows)
Wd = S.pivot_table(index=['subset', 'horizon', 'model'], columns='version', values=['smae', 'rank12', 'n_points'], aggfunc='first')
Wd.columns = [f'{a}_{b}' for a, b in Wd.columns]
Wd = Wd.reset_index()
Wd['smae_change'] = Wd.smae_overlap_removed - Wd.smae_original_4690
Wd['smae_pct_change'] = 100 * Wd.smae_change / Wd.smae_original_4690
Wd['rank_change'] = Wd.rank12_overlap_removed - Wd.rank12_original_4690
Wd['horizon'] = Wd.horizon.astype(str)
Wd.to_csv(OUT / 'origin_overlap_sensitivity.csv', index=False)

# ---------------------------------------------------------------- paired CI before/after (PP-Former - comparator)
comps = [m for m in M12 if m != 'PP-Former']
def paired(mask, sub, h, ver, seed0):
    d = W[mask].copy()
    for c in comps: d[f'd|{c}'] = d['PP-Former'] - d[c]
    draws = {kb: BL.boot(d, {c: (f'd|{c}', None) for c in comps}, kb[1], REPS, seed=seed0 + i, kind=kb[0])
             for i, kb in enumerate(BOOTS)}
    out = []
    for c in comps:
        r = dict(subset=sub, horizon=h, version=ver, comparator=LABEL.get(c, c), n_points=len(d),
                 pp_smae=BL.macro(d, 'PP-Former'), comparator_smae=BL.macro(d, c), difference=BL.macro(d, f'd|{c}'))
        for i, (kb, dr) in enumerate(draws.items()):
            x, comp = dr[c]; v = x[np.isfinite(x)]
            t = f'{"moving" if kb[0] == "mbb" else "circular"}_{kb[1]}w'
            r[f'{t}_lower'] = float(np.quantile(v, .025)); r[f'{t}_upper'] = float(np.quantile(v, .975))
            r[f'{t}_excludes0'] = bool(r[f'{t}_lower'] > 0 or r[f'{t}_upper'] < 0)
            r[f'{t}_complete_share'] = float(comp.mean()); r[f'{t}_valid_reps'] = int(len(v)); r[f'{t}_seed'] = seed0 + i
        out.append(r)
    return out

PR = []
for j, (sub, mk) in enumerate(SUB.items()):
    if sub == 'historical_peak_keys': continue        # peak inference uses the peak-level bootstrap below
    for ver, vm in [('original_4690', mk), ('overlap_removed', mk & ~W.excluded)]:
        PR += paired(vm, sub, 'all', ver, 30000 + 10 * j)            # same seeds as the v30 audit
        if sub == 'all':
            for h in [1, 2, 3, 4]:
                PR += paired(vm & (W.horizon == h), sub, h, ver, 31000 + 10 * j + h)
PR = pd.DataFrame(PR)
PR.to_csv(OUT / 'origin_overlap_paired_ci.csv', index=False)
AV.to_csv(OUT / 'origin_overlap_information_availability.csv', index=False)

# ---------------------------------------------------------------- print
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500); pd.set_option('display.max_columns', 40)
print(AV.to_string(index=False))
print('excluded keys by fold', W[W.excluded].groupby('fold').size().to_dict(), 'total', int(W.excluded.sum()))
print('excluded origins', W[W.excluded].groupby('fold').origin.agg(lambda o: sorted({x.date().isoformat() for x in o})).to_dict())
for s, m in SUB.items():
    print(f'{s}: original {int(m.sum())}, excluded {int((m & W.excluded).sum())}, kept {int((m & ~W.excluded).sum())}')
t = Wd[(Wd.subset == 'all') & (Wd.horizon == 'all')].sort_values('smae_overlap_removed')
print(t[['model', 'n_points_original_4690', 'n_points_overlap_removed', 'smae_original_4690', 'smae_overlap_removed',
         'smae_pct_change', 'rank12_original_4690', 'rank12_overlap_removed']].round(4).to_string(index=False))
cc = ['comparator', 'version', 'difference', 'moving_4w_lower', 'moving_4w_upper', 'moving_8w_lower', 'moving_8w_upper',
      'circular_4w_lower', 'circular_4w_upper', 'circular_8w_lower', 'circular_8w_upper']
print(PR[(PR.subset == 'all') & (PR.horizon == 'all')].sort_values(['comparator', 'version'])[cc].round(4).to_string(index=False))
