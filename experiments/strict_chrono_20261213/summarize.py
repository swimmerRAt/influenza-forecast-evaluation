"""Strict chronological re-evaluation: scores after the validation-only lock (run only when evaluation is complete).
Primary: raw (pre-calibration) ensemble sMAE on the common test keys (origin >= test availability, all 12 methods),
paper training-SD denominators (old and new predictions on the same scale). Paired MBB (bootlib) blocks 4/8, 2,000 reps."""
import hashlib, json, sys, warnings
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parent; PF = P / 'prof_feedback_20261210'
sys.path.insert(0, str(PF))
import numpy as np, pandas as pd, bootlib as BL, korea_preds as K
warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
KEY = K.KEY; OUT = H / 'summary'; OUT.mkdir(exist_ok=True)
NEURAL = ['PP-Former', 'PatchTST', 'TimeBridge', 'TimeMixer', 'ModernTCN', 'iTransformer']
BASE = {'Persistence': 'Persistence', 'Seasonal naive': 'Seasonal Naive', 'Climatology': 'Historical Seasonal Mean',
        'AR (log)': 'Log-scale AR', 'Seasonal AR': 'Seasonal AR', 'Analog': 'Analog'}
M12 = ['PP-Former', 'Log-scale AR', 'Analog', 'TimeMixer', 'PatchTST', 'Persistence', 'iTransformer', 'Historical Seasonal Mean',
       'TimeBridge', 'ModernTCN', 'Seasonal AR', 'Seasonal Naive']
GRID = np.round(np.arange(.8, 1.401, .02), 2)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock = json.loads((H / 'selection_locked.json').read_text()); assert lock['test_scoring_before_lock'] is False
# ------------------------------------------------ new ensembles
def ens(members, split):
    ds = [pd.read_csv(H / 'jobs' / m / 'predictions.csv', parse_dates=['date', 'origin']) for m in members]
    a = pd.concat([d[d.split == split] for d in ds]); assert (a.groupby(KEY).size() == len(members)).all()
    return a.groupby(KEY, as_index=False).agg(origin=('origin', 'first'), y_true=('y_true', 'first'), sd_new=('sd', 'first'), y_pred=('y_pred', 'mean'))
NEW = {}; sel_rows = []
for s in lock['selections']:
    for split in ['val', 'cal', 'test']:
        NEW.setdefault((s['model'], split), []).append(ens(s['members'], split).assign(model=s['model']))
    sel_rows.append(dict(model=s['model'], fold=s['fold'], choice=s['choice'], n_members=len(s['members']), val_smae=s['val_smae'],
                         members='|'.join(s['members']), model_pt_sha256='|'.join(sha(H / 'jobs' / m / 'model.pt')[:16] for m in s['members'])))
NEW = {k: pd.concat(v, ignore_index=True) for k, v in NEW.items()}
pd.DataFrame(sel_rows).to_csv(OUT / 'selection_locked_table.csv', index=False)
# ------------------------------------------------ old predictions (Table A9-12 sources)
old = []
for m in NEURAL:
    d = pd.read_csv(PF / f'round2/analysis/results/lagw_predictions_{m}.csv.gz', parse_dates=['date', 'origin'])
    old.append(d[d.split == 'test'].assign(model=m))
b = pd.read_csv(PF / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'], low_memory=False)
b = b[(b.region == 'Korea') & (b.split == 'test')].rename(columns={'method': 'model'}); b['model'] = b.model.map(BASE)
old.append(b)
OLD = K.keys.merge(pd.concat([o[KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']] for o in old]), on=KEY, how='left')
assert (OLD.groupby('model').size() == 4690).all() and OLD.y_pred.notna().all()
SD = OLD.drop_duplicates(['fold', 'age_group'])[['fold', 'age_group', 'sd']]
# ------------------------------------------------ common keys
nt = NEW[('PP-Former', 'test')]
common = nt[KEY].copy()
for m in NEURAL: assert len(NEW[(m, 'test')].merge(common, on=KEY)) == len(common) == len(NEW[(m, 'test')])
common = common.merge(K.keys, on=KEY, validate='one_to_one')
v31 = pd.read_csv(P / 'eid_v31_final_audit_20261211/csv/excluded_evaluation_keys.csv', parse_dates=['date'])
v31keep = K.keys.merge(v31[KEY], on=KEY, how='left', indicator=True).query('_merge == "left_only"')[KEY]
same_as_v31 = len(common) == len(v31keep) and len(common.merge(v31keep, on=KEY)) == len(common)
print('common test keys', len(common), 'identical to v31 overlap-removed set:', same_as_v31)
common.to_csv(OUT / 'common_test_keys.csv', index=False)
# ------------------------------------------------ calibration (secondary): fold x horizon multiplier on the calibration season
def calib(model):
    c = NEW[(model, 'cal')].merge(SD, on=['fold', 'age_group']); mult = {}
    for (f, h), g in c.groupby(['fold', 'horizon']):
        sc = [((g.y_pred * k - g.y_true).abs() / g.sd).groupby(g.age_group).mean().mean() for k in GRID]
        mult[(f, h)] = float(GRID[int(np.argmin(sc))])
    return mult
CAL = {m: calib(m) for m in NEURAL}
pd.DataFrame([dict(model=m, fold=f, horizon=h, multiplier=v) for m, d in CAL.items() for (f, h), v in d.items()]).to_csv(OUT / 'calibration_multipliers.csv', index=False)
# ------------------------------------------------ assemble
rows = []
for m in NEURAL:
    t = NEW[(m, 'test')].merge(SD, on=['fold', 'age_group'])
    t['y_pred_cal'] = t.y_pred * [CAL[m][(f, h)] for f, h in zip(t.fold, t.horizon)]
    rows.append(t.assign(version='new'))
for m in BASE.values():                                   # baselines: fit only on pre-test data -> identical under the strict design
    rows.append(OLD[OLD.model == m].assign(version='new', y_pred_cal=lambda d: d.y_pred, sd_new=lambda d: d.sd))
rows.append(OLD.assign(version='old', y_pred_cal=np.nan, sd_new=np.nan))
A = pd.concat(rows, ignore_index=True)
A['ae'] = (A.y_pred - A.y_true).abs() / A.sd; A['ae_cal'] = (A.y_pred_cal - A.y_true).abs() / A.sd
A['ae_newsd'] = (A.y_pred - A.y_true).abs() / A.sd_new; A['season'] = A.fold
A = A.merge(K.phases()[KEY + ['phase_0.50']], on=KEY, how='left')
A.to_csv(OUT / 'all_test_points.csv.gz', index=False)
Ac = A.merge(common, on=KEY)
# check old-restricted equals v31 numbers
v31s = pd.read_csv(P / 'eid_v31_final_audit_20261211/csv/origin_overlap_sensitivity.csv')
v31s = v31s[(v31s.subset == 'all') & (v31s.horizon == 'all')].set_index('model')
LBL = {'Historical seasonal mean': 'Historical Seasonal Mean', 'Seasonal naive': 'Seasonal Naive'}
tab = []
for m in M12:
    o = A[(A.version == 'old') & (A.model == m)]; oc = Ac[(Ac.version == 'old') & (Ac.model == m)]; n = Ac[(Ac.version == 'new') & (Ac.model == m)]
    r = dict(model=m, old_4690=BL.macro(o, 'ae'), old_common=BL.macro(oc, 'ae'), new_retrained=BL.macro(n, 'ae'),
             new_retrained_calibrated=BL.macro(n, 'ae_cal'), new_retrained_newSD=BL.macro(n, 'ae_newsd'), n_common=len(n))
    for f in ['F2', 'F3', 'F4', 'F5']:
        r[f'old_common_{f}'] = BL.macro(oc[oc.fold == f], 'ae'); r[f'new_{f}'] = BL.macro(n[n.fold == f], 'ae')
    for ph in ['rising', 'stable', 'falling']:
        r[f'new_{ph}'] = BL.macro(n[n['phase_0.50'] == ph], 'ae'); r[f'old_common_{ph}'] = BL.macro(oc[oc['phase_0.50'] == ph], 'ae')
    vk = {v: k for k, v in LBL.items()}.get(m, m)
    r['v31_overlap_removed'] = float(v31s.loc[vk, 'smae_overlap_removed']) if vk in v31s.index else np.nan
    tab.append(r)
T = pd.DataFrame(tab)
for c in ['old_4690', 'old_common', 'new_retrained']:
    T[f'rank_{c}'] = np.nan; m12 = T.model.isin(M12); T.loc[m12, f'rank_{c}'] = T.loc[m12, c].rank(method='min')
T.to_csv(OUT / 'table_A9_13.csv', index=False)
assert np.allclose(T.old_common, T.v31_overlap_removed, atol=1e-9), T[['model', 'old_common', 'v31_overlap_removed']]
# ------------------------------------------------ paired bootstrap
w = Ac.pivot_table(index=KEY + ['origin', 'season', 'phase_0.50'], columns=['version', 'model'], values='ae').reset_index()
w.columns = ['|'.join(c).strip('|') if isinstance(c, tuple) else c for c in w.columns]
ser = {}
for m in M12[1:]:
    k = f'new: PP-Former - {m}'; w[k] = w['new|PP-Former'] - w[f'new|{m}']; ser[k] = (k, None)
    k = f'old: PP-Former - {m}'; w[k] = w['old|PP-Former'] - w[f'old|{m}']; ser[k] = (k, None)
for m in NEURAL:
    k = f'{m}: new - old'; w[k] = w[f'new|{m}'] - w[f'old|{m}']; ser[k] = (k, None)
C = []
for kind in ['mbb', 'cbb']:
    for blk in [4, 8]:
        dr = BL.boot(w, ser, blk, seed=20261213 + blk + (100 if kind == 'cbb' else 0), kind=kind)
        for k in ser: C.append(BL.summarize(k, BL.macro(w, k), *dr[k], dict(kind=kind, block_weeks=blk)))
C = pd.DataFrame(C); C.to_csv(OUT / 'paired_contrasts.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T[['model', 'old_4690', 'old_common', 'new_retrained', 'rank_old_common', 'rank_new_retrained', 'new_retrained_calibrated', 'new_retrained_newSD']].round(4).to_string(index=False))
print(C[(C.kind == 'mbb')].pivot_table(index='contrast', columns='block_weeks', values=['estimate', 'lower95', 'upper95']).round(4).to_string())
