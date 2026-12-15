"""Full re-run with weather restricted to the last completed week (round2/gpu arms lagw_*), Korea F2-F5, 4,690 keys.
1. Selection: the paper's validation-only rule per model x fold (seed-0 top-2 of 8 candidates -> top1/top2/equal-top2 five-seed
   ensembles -> lowest validation sMAE; ties: fewer members, then name), exactly as korea_six_models_20261123/launch.py.
2. Scores for the 6 models (+ persistence) vs the paper; paired MBB CIs (blocks 4/8, 2,000 reps).
3. Re-runs under lagged weather: Exp 1 (component removal by phase; korea-only = selection over c0/c4 in lagw_korea_only,
   peak-preserving pooling removal = weather_lag_20261209 nopeak_lag locked members),
   Exp 5 (alarm; L4 rule, calibration-season multipliers; fold-pooled rates + paired CIs)."""
import sys, json; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL, korea_preds as K
G = R / 'round2/gpu/arms'; OUT = H / 'results'; KEY = K.KEY; FOLDS = ['F2', 'F3', 'F4', 'F5']; PH = ['rising', 'stable', 'falling']
_c = {}
def pred(arm, jid):
    if (arm, jid) not in _c:
        p = G / arm / 'jobs' / jid; assert (p / 'evaluation_complete.json').exists(), p
        _c[(arm, jid)] = pd.read_csv(p / 'predictions.csv', parse_dates=['date', 'origin'])
    return _c[(arm, jid)]
def ens(arm, jids, split):
    a = pd.concat([pred(arm, j) for j in jids]); a = a[a.split == split]
    assert (a.groupby(KEY).size() == len(jids)).all()
    return a.groupby(KEY, as_index=False).agg(origin=('origin', 'first'), y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
def vscore(e): return float(((e.y_pred - e.y_true).abs() / e.sd).groupby([e.age_group, e.horizon]).mean().mean())
def select(arm, model, cands):
    log = []; parts = {s: [] for s in ['val', 'cal', 'test']}
    for f in FOLDS:
        s0 = sorted(cands, key=lambda c: (json.loads((G / arm / 'jobs' / f'{model}_{f}_{c}_s0/complete.json').read_text())['val_smae'], f'{model}_{f}_{c}_s0'))[:2]
        opts = {c: [f'{model}_{f}_{c}_s{s}' for s in range(5)] for c in s0}; opts['equal_top2'] = opts[s0[0]] + opts[s0[1]]
        sc = sorted((vscore(ens(arm, js, 'val')), len(js), name) for name, js in opts.items()); ch = sc[0][2]
        log.append(dict(arm=arm, model=model, fold=f, seed0_top2='|'.join(s0), choice=ch, val_smae=sc[0][0], members='|'.join(opts[ch])))
        for s in parts: parts[s].append(ens(arm, opts[ch], s))
    out = {s: pd.concat(v, ignore_index=True) for s, v in parts.items()}
    t = K.keys.merge(out['test'], on=KEY, how='left', validate='one_to_one'); assert t.y_pred.notna().all()
    out['test'] = t.assign(ae=(t.y_pred - t.y_true).abs() / t.sd, season=t.fold)
    return out, log
CANDS = [f'c{i}' for i in range(8)]
sysl = {}; logs = []
for m in K.MODELS:
    sysl[m], lg = select('lagw_pretrain', m, CANDS); logs += lg
sysl['KoreaOnly'], lg = select('lagw_korea_only', 'PP-Former', ['c0', 'c4']); logs += lg
L = pd.DataFrame(logs); L.to_csv(OUT / 'lagw_selection.csv', index=False)
paper_sel = pd.DataFrame([dict(model=r['model'], fold=r['fold'], paper_choice=r['choice'], paper_members='|'.join(r['members'])) for r in K.SEL['reference']])
L = L.merge(paper_sel, on=['model', 'fold'], how='left'); L['same_members_as_paper'] = L.members == L.paper_members
L.to_csv(OUT / 'lagw_selection.csv', index=False)
json.dump([dict(model=r.model, fold=r.fold, choice=r.choice, members=r.members.split('|')) for r in L.itertuples() if r.arm == 'lagw_pretrain'],
          open(OUT / 'lagw_selection_locked.json', 'w'), indent=1)
for k, v in sysl.items():
    pd.concat([v['val'].assign(split='val'), v['cal'].assign(split='cal'), v['test'].assign(split='test')]).to_csv(OUT / f'lagw_predictions_{k}.csv.gz', index=False)
# ---------- 2. scores
pers = K.persistence(); ph = K.phases()[KEY + ['phase_0.50']]
paper = {m: K.system('reference', m) for m in K.MODELS}
reflag = {m: K.system('reference', m, 'lag') for m in K.MODELS}
base = K.keys[KEY].copy()
def add(name, d):
    global base; base = base.merge(d[KEY + ['origin', 'ae']].rename(columns={'ae': name}) if 'origin' not in base else d[KEY + ['ae']].rename(columns={'ae': name}), on=KEY, validate='one_to_one')
for m in K.MODELS: add(f'{m}|lagw', sysl[m]['test']); add(f'{m}|paper', paper[m]); add(f'{m}|lockedcfg_lag', reflag[m])
add('Persistence', pers); add('KoreaOnly|lagw', sysl['KoreaOnly']['test'])
add('NoPeak|lag', K.system('nopeak', 'PP-Former', 'lag')); add('KoreaOnly|lockedcfg_lag', K.system('korea_only', 'PP-Former', 'lag'))
base = base.merge(ph, on=KEY); base['season'] = base.fold
cols = [c for c in base.columns if '|' in c or c == 'Persistence']
lev = []
for c in cols:
    r = dict(system=c, all=BL.macro(base, c)); r.update({p: BL.macro(base[base['phase_0.50'] == p], c) for p in PH}); lev.append(r)
lev = pd.DataFrame(lev); lev.to_csv(OUT / 'lagw_smae.csv', index=False)
con = {}
for m in K.MODELS: con[f'{m}: lagw - paper'] = (f'{m}|lagw', f'{m}|paper')
for m in K.MODELS[1:]: con[f'lagw: PP-Former - {m}'] = ('PP-Former|lagw', f'{m}|lagw')
con['lagw: PP-Former - Persistence'] = ('PP-Former|lagw', 'Persistence')
con['lagw: KoreaOnly - PP-Former (Exp1 multinational removal)'] = ('KoreaOnly|lagw', 'PP-Former|lagw')
con['lag: NoPeak - PP-Former (Exp1 pooling removal, locked cfg)'] = ('NoPeak|lag', 'PP-Former|lagw')
for k, (a, b) in con.items(): base[k] = base[a] - base[b]
rows = []
for blk in [4, 8]:
    ser = {(k, p): (k, None if p == 'all' else base['phase_0.50'].eq(p)) for k in con for p in ['all'] + PH}
    dr = BL.boot(base, {f'{a}|{p}': v for (a, p), v in ser.items()}, blk, seed=6600 + blk)
    for (k, p), (col, mk) in ser.items():
        rows.append(BL.summarize(k, BL.macro(base if mk is None else base[mk], col), *dr[f'{k}|{p}'], dict(phase=p, block_weeks=blk)))
    for k in con:
        if 'Exp1' not in k: continue
        for a_, b_ in [('rising', 'stable'), ('rising', 'falling')]:
            xa, ca = dr[f'{k}|{a_}']; xb, cb = dr[f'{k}|{b_}']
            est = BL.macro(base[base['phase_0.50'] == a_], k) - BL.macro(base[base['phase_0.50'] == b_], k)
            rows.append(BL.summarize(k, est, xa - xb, ca & cb, dict(phase=f'{a_}_minus_{b_}', block_weeks=blk)))
C = pd.DataFrame(rows); C.to_csv(OUT / 'lagw_contrasts.csv', index=False)
# ---------- 3. Exp 5 under lagged weather
q = pd.read_csv(P / 'matched_protocol_20261205/l4/decisions.csv')[['fold', 'age_group', 'q75']].drop_duplicates()
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date']); ili = panel.set_index(['age_group', 'date']).ili
fr = []
for m in ['PP-Former', 'PatchTST']:
    for s in ['cal', 'test']: fr.append(sysl[m][s][KEY + ['origin', 'y_true', 'y_pred']].assign(model=m, split=s))
b0 = pd.concat([x for x in fr if x.model.iloc[0] == 'PP-Former']).copy()
b0['y_pred'] = [ili[(a, o - pd.Timedelta(days=7))] for a, o in zip(b0.age_group, b0.origin)]
D = pd.concat(fr + [b0.assign(model='Persistence'), b0.assign(model='Observed')]).merge(q, on=['fold', 'age_group']); D['event'] = D.y_true >= D.q75
mm = {}
for (f, m), g in D[D.split == 'cal'].groupby(['fold', 'model']):
    r = np.sort((g.y_pred / g.q75)[~g.event].to_numpy())[::-1]; mm[(f, m)] = 1.0 if m == 'Observed' else float(np.clip(r[int(np.floor(.15 * len(r)))], .2, 5))
T = D[D.split == 'test'].copy(); T['alarm'] = T.y_pred >= np.array([mm[(f, m)] for f, m in zip(T.fold, T.model)]) * T.q75
T = T.merge(ph, on=KEY)
def rates(g): return pd.Series(dict(sens=g[g.event].alarm.mean(), fpr=g[~g.event].alarm.mean(), ppv=g[g.alarm].event.mean(),
                                    rising_det=g[g.event & g['phase_0.50'].eq('rising')].alarm.mean()))
A = T.groupby('model').apply(lambda g: g.groupby('fold').apply(rates, include_groups=False).mean(), include_groups=False)
A.to_csv(OUT / 'lagw_alarm_classification.csv')
W = T.pivot_table(index=['fold', 'origin', 'age_group', 'horizon', 'event', 'phase_0.50'], columns='model', values='alarm').reset_index()
M = ['Observed', 'Persistence', 'PP-Former']; ar = []
for blk in [4, 8]:
    rng = np.random.default_rng(7700 + blk); per = []
    for f, g in W.groupby('fold'):
        cal = pd.date_range(g.origin.min(), g.origin.max(), freq='7D'); n = len(cal); pos = {d: i for i, d in enumerate(cal)}
        ix = BL._index(n, blk, 2000, rng, 'mbb'); w = np.zeros((2000, n)); np.add.at(w, (np.repeat(np.arange(2000), ix.shape[1]), ix.ravel()), 1)
        wt = w[:, g.origin.map(pos).to_numpy()]; ev = g.event.to_numpy(bool); rs = g['phase_0.50'].eq('rising').to_numpy()
        per.append({m: dict(sens=(wt[:, ev] @ g[m].to_numpy(float)[ev]) / wt[:, ev].sum(1), fpr=(wt[:, ~ev] @ g[m].to_numpy(float)[~ev]) / wt[:, ~ev].sum(1),
                            rising_det=(wt[:, ev & rs] @ g[m].to_numpy(float)[ev & rs]) / wt[:, ev & rs].sum(1)) for m in M})
    bt = {m: {k: np.nanmean(np.vstack([p[m][k] for p in per]), 0) for k in ['sens', 'fpr', 'rising_det']} for m in M}
    for comp in ['Observed', 'Persistence']:
        for k in ['sens', 'fpr', 'rising_det']:
            ar.append(BL.summarize(f'{k}: PP-Former - {comp}', A.loc['PP-Former', k] - A.loc[comp, k], bt['PP-Former'][k] - bt[comp][k], np.ones(2000, bool), dict(block_weeks=blk)))
pd.DataFrame(ar).to_csv(OUT / 'lagw_alarm_contrasts.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print(L[L.arm == 'lagw_pretrain'][['model', 'fold', 'choice', 'paper_choice', 'same_members_as_paper']].to_string(index=False))
print(lev.round(4).to_string(index=False))
print(C[(C.block_weeks == 4) & C.phase.isin(['all', 'rising', 'rising_minus_stable', 'rising_minus_falling'])][['contrast', 'phase', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
print(A.round(3)); print(pd.DataFrame(ar).query('block_weeks == 4')[['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(3).to_string(index=False))
