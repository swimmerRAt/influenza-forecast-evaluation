"""Exp 4 analysis: multinational pretraining vs joint fine-tuning (Korea, F2-F5, 4,690 test points).
Arms: A target-only (no foreign data), B pretraining + Korea-only fine-tuning, C pretraining + joint fine-tuning,
D joint fine-tuning without pretraining (extra cell completing the 2x2).
Primary (fixed recipe): per fold, 5-seed equal-weight ensembles of one candidate; same architecture/optimizer within a
loss family (mae: c4-c7, pinball: c0-c3), source corpus big or bignh. Contrasts are averaged over the two corpora.
Secondary (selection-matched): the paper's validation-only selection rule (seed-0 top-2 candidates -> top1 / top2 /
equal-top2 ensembles -> lowest validation sMAE) applied within each arm's candidate set.
Uncertainty: paired MBB over origins within season (blocks 4/8, 2,000 reps), overall and by epidemic phase (q=0.50)."""
import sys, json; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import numpy as np, pandas as pd, bootlib as BL, korea_preds as K
OUT = H / 'results'; OUT.mkdir(exist_ok=True)
FOLDS = ['F2', 'F3', 'F4', 'F5']; KEY = K.KEY
ARMDIR = {'A': 'korea_only', 'B': 'pretrain', 'C': 'pretrain', 'D': 'nopretrain_joint'}
def jobdir(arm, fold, c, s): return H / 'arms' / ARMDIR[arm] / 'jobs' / f'PP-Former_{fold}_{c}_s{s}'
_cache = {}
def preds(arm, fold, c, s, split):
    k = (arm, fold, c, s)
    if k not in _cache:
        p = jobdir(arm, fold, c, s); assert (p / 'evaluation_complete.json').exists(), p
        _cache[k] = pd.read_csv(p / 'predictions.csv', parse_dates=['date', 'origin'])
    d = _cache[k]; return d[d.split == split]
def ens(arm, fold, members, split='test'):
    a = pd.concat([preds(arm, fold, c, s, split) for c, s in members])
    e = a.groupby(KEY, as_index=False).agg(origin=('origin', 'first'), y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
    assert (a.groupby(KEY).size() == len(members)).all()
    return e
def val_score(arm, fold, members):
    e = ens(arm, fold, members, 'val'); e['ae'] = (e.y_pred - e.y_true).abs() / e.sd
    return float(e.groupby(['age_group', 'horizon']).ae.mean().mean())
def system_fixed(arm, cand):
    parts = []
    for f in FOLDS:
        e = ens(arm, f, [(cand, s) for s in range(5)])
        parts.append(K.keys[K.keys.fold == f].merge(e, on=KEY, validate='one_to_one'))
    d = pd.concat(parts, ignore_index=True); return d.assign(ae=(d.y_pred - d.y_true).abs() / d.sd)
def select(arm, cands):
    parts = []; log = []
    for f in FOLDS:
        s0 = sorted(cands, key=lambda c: val_score(arm, f, [(c, 0)]))[:2]
        opts = {s0[0]: [(s0[0], s) for s in range(5)], s0[1]: [(s0[1], s) for s in range(5)],
                'equal_top2': [(c, s) for c in s0 for s in range(5)]}
        sc = {k: val_score(arm, f, v) for k, v in opts.items()}; ch = min(sc, key=sc.get)
        log.append(dict(arm=arm, fold=f, candidates='|'.join(cands), seed0_top2='|'.join(s0), choice=ch, val_smae=sc[ch],
                        members='|'.join(f'{c}_s{s}' for c, s in opts[ch])))
        parts.append(K.keys[K.keys.fold == f].merge(ens(arm, f, opts[ch]), on=KEY, validate='one_to_one'))
    d = pd.concat(parts, ignore_index=True); return d.assign(ae=(d.y_pred - d.y_true).abs() / d.sd), log
ctx = K.phases()[KEY + ['phase_0.50']]
PH = ['rising', 'stable', 'falling']
def table(systems, label):
    rows = []
    for name, d in systems.items():
        m = d.merge(ctx, on=KEY)
        r = dict(design=label, system=name, all=BL.macro(m.assign(season=m.fold), 'ae'))
        for p in PH: r[p] = BL.macro(m[m['phase_0.50'] == p].assign(season=lambda x: x.fold), 'ae')
        rows.append(r)
    return rows
def contrasts(systems, pairs, label):
    base = None
    for name, d in systems.items():
        z = d[KEY + ['origin', 'ae']].rename(columns={'ae': name})
        base = z if base is None else base.merge(z.drop(columns='origin'), on=KEY, validate='one_to_one')
    base = base.merge(ctx, on=KEY); base['season'] = base.fold
    rows = []
    for cname, (plus, minus) in pairs.items():
        # plus/minus: list of system names averaged with equal weight
        base[cname] = base[plus].mean(axis=1) - base[minus].mean(axis=1)
    for block in [4, 8]:
        ser = {}
        for cname in pairs:
            ser[(cname, 'all')] = (cname, None)
            for p in PH: ser[(cname, p)] = (cname, base['phase_0.50'].eq(p))
        dr = BL.boot(base, {f'{a}|{b}': v for (a, b), v in ser.items()}, block, seed=20261210 + block)
        for (cname, p), (col, mk) in ser.items():
            est = BL.macro(base if mk is None else base[mk], col)
            rows.append(BL.summarize(cname, est, *dr[f'{cname}|{p}'], dict(design=label, phase=p, block_weeks=block)))
        for cname in pairs:
            for a, b in [('rising', 'stable'), ('rising', 'falling')]:
                ea = BL.macro(base[base['phase_0.50'].eq(a)], cname); eb = BL.macro(base[base['phase_0.50'].eq(b)], cname)
                xa, ca = dr[f'{cname}|{a}']; xb, cb = dr[f'{cname}|{b}']
                rows.append(BL.summarize(cname, ea - eb, xa - xb, ca & cb, dict(design=label, phase=f'{a}_minus_{b}', block_weeks=block)))
    return rows
levels = []; cis = []; logs = []
# ---- primary: fixed recipes
FAM = {'mae': dict(A='c4', B={'big': 'c4', 'bignh': 'c5'}, C={'big': 'c6', 'bignh': 'c7'}),
       'pinball': dict(A='c0', B={'big': 'c0', 'bignh': 'c1'}, C={'big': 'c2', 'bignh': 'c3'})}
for fam, g in FAM.items():
    sy = {'A': system_fixed('A', g['A'])}
    for src in ['big', 'bignh']:
        sy[f'B_{src}'] = system_fixed('B', g['B'][src]); sy[f'C_{src}'] = system_fixed('C', g['C'][src]); sy[f'D_{src}'] = system_fixed('D', g['C'][src])
    levels += table(sy, f'fixed_{fam}')
    pairs = {'B-A (pretraining effect)': (['B_big', 'B_bignh'], ['A', 'A']),
             'C-B (foreign data added in fine-tuning)': (['C_big', 'C_bignh'], ['B_big', 'B_bignh']),
             'C-A (total multinational strategy)': (['C_big', 'C_bignh'], ['A', 'A']),
             'D-A (joint fine-tuning without pretraining)': (['D_big', 'D_bignh'], ['A', 'A']),
             'C-D (pretraining given joint fine-tuning)': (['C_big', 'C_bignh'], ['D_big', 'D_bignh'])}
    cis += contrasts(sy, pairs, f'fixed_{fam}')
    for src in ['big', 'bignh']:
        cis += contrasts(sy, {f'B-A [{src}]': ([f'B_{src}'], ['A']), f'C-B [{src}]': ([f'C_{src}'], [f'B_{src}']),
                              f'C-A [{src}]': ([f'C_{src}'], ['A'])}, f'fixed_{fam}_{src}')
# ---- secondary: selection-matched systems
sel = {}
for name, arm, cands in [('A_sel', 'A', ['c0', 'c4']), ('B_sel', 'B', ['c0', 'c1', 'c4', 'c5']), ('C_sel', 'C', ['c2', 'c3', 'c6', 'c7']),
                         ('D_sel', 'D', ['c2', 'c3', 'c6', 'c7']), ('Full_sel', 'B', [f'c{i}' for i in range(8)])]:
    if name == 'Full_sel':   # all 8 candidates live in the 'pretrain' arm
        sel[name], lg = select('B', cands)
    else:
        sel[name], lg = select(arm, cands)
    logs += lg
paper = K.system('reference')
sel['Paper'] = paper
levels += table(sel, 'selection_matched')
cis += contrasts(sel, {'B-A (pretraining effect)': (['B_sel'], ['A_sel']), 'C-B (foreign data added in fine-tuning)': (['C_sel'], ['B_sel']),
                       'C-A (total)': (['C_sel'], ['A_sel']), 'D-A (joint FT without pretraining)': (['D_sel'], ['A_sel']),
                       'C-D (pretraining given joint FT)': (['C_sel'], ['D_sel']), 'Full_sel-A_sel': (['Full_sel'], ['A_sel']),
                       'Paper-A_sel': (['Paper'], ['A_sel'])}, 'selection_matched')
pd.DataFrame(levels).to_csv(OUT / 'smae_levels.csv', index=False)
pd.DataFrame(cis).to_csv(OUT / 'contrasts.csv', index=False)
pd.DataFrame(logs).to_csv(OUT / 'selection_log.csv', index=False)
pd.set_option('display.width', 230); pd.set_option('display.max_rows', 300)
print(pd.DataFrame(levels).round(4).to_string(index=False)); print(pd.DataFrame(logs)[['arm', 'fold', 'candidates', 'choice', 'val_smae']].to_string(index=False))
c = pd.DataFrame(cis); print(c[(c.block_weeks == 4) & (c.design.isin(['fixed_mae', 'selection_matched']))][['design', 'contrast', 'phase', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
