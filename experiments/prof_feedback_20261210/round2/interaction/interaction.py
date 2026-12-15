"""2x2 interaction contrast for Exp 4 (pretraining x joint fine-tuning), paired MBB (blocks 4/8, 2,000 reps).
Cells: A = no pretraining, Korea-only FT; B = pretraining, Korea-only FT; C = pretraining, joint FT; D = no pretraining, joint FT.
Interaction I = (C - B) - (D - A) = (C - D) - (B - A): does the joint fine-tuning effect depend on pretraining?
Also reported: main effects averaged over the other factor, P = ((B - A) + (C - D))/2, J = ((D - A) + (C - B))/2.
Designs: fixed recipes (mae / pinball family; corpus big, bignh, and their average) and selection-matched (paper rule).
Usage: interaction.py paper   -> exp4 arms (paper weather input)
       interaction.py lagw    -> round2 lagged-weather arms (weather = last completed week)"""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL, korea_preds as K
COND = sys.argv[1] if len(sys.argv) > 1 else 'paper'
if COND == 'paper': ROOT = R / 'exp4/arms'; ARMDIR = {'A': 'korea_only', 'B': 'pretrain', 'C': 'pretrain', 'D': 'nopretrain_joint'}
else: ROOT = R / 'round2/gpu/arms'; ARMDIR = {'A': 'lagw_korea_only', 'B': 'lagw_pretrain', 'C': 'lagw_pretrain', 'D': 'lagw_nopretrain_joint'}
OUT = H / 'results'; OUT.mkdir(exist_ok=True)
FOLDS = ['F2', 'F3', 'F4', 'F5']; KEY = K.KEY; PH = ['rising', 'stable', 'falling']
_c = {}
def preds(arm, fold, c, s, split):
    k = (arm, fold, c, s)
    if k not in _c:
        p = ROOT / ARMDIR[arm] / 'jobs' / f'PP-Former_{fold}_{c}_s{s}'; assert (p / 'evaluation_complete.json').exists(), p
        _c[k] = pd.read_csv(p / 'predictions.csv', parse_dates=['date', 'origin'])
    d = _c[k]; return d[d.split == split]
def ens(arm, fold, mem, split='test'):
    a = pd.concat([preds(arm, fold, c, s, split) for c, s in mem])
    return a.groupby(KEY, as_index=False).agg(origin=('origin', 'first'), y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
def val(arm, fold, mem):
    e = ens(arm, fold, mem, 'val'); return float(((e.y_pred - e.y_true).abs() / e.sd).groupby([e.age_group, e.horizon]).mean().mean())
def fin(parts):
    d = pd.concat(parts, ignore_index=True); return d.assign(ae=(d.y_pred - d.y_true).abs() / d.sd)
def fixed(arm, c): return fin([K.keys[K.keys.fold == f].merge(ens(arm, f, [(c, s) for s in range(5)]), on=KEY, validate='one_to_one') for f in FOLDS])
def select(arm, cands):
    parts = []
    for f in FOLDS:
        s0 = sorted(cands, key=lambda c: (val(arm, f, [(c, 0)]), c))[:2]
        o = {s0[0]: [(s0[0], s) for s in range(5)], s0[1]: [(s0[1], s) for s in range(5)], 'eq': [(c, s) for c in s0 for s in range(5)]}
        sc = {k: val(arm, f, v) for k, v in o.items()}; ch = min(sc, key=sc.get)
        parts.append(K.keys[K.keys.fold == f].merge(ens(arm, f, o[ch]), on=KEY, validate='one_to_one'))
    return fin(parts)
ctx = K.phases()[KEY + ['phase_0.50']]
def analyse(sy, cells, label):
    """cells: dict A/B/C/D -> list of system names averaged with equal weight."""
    base = None
    for n, d in sy.items():
        z = d[KEY + ['origin', 'ae']].rename(columns={'ae': n})
        base = z if base is None else base.merge(z.drop(columns='origin'), on=KEY, validate='one_to_one')
    base = base.merge(ctx, on=KEY); base['season'] = base.fold
    for x in 'ABCD': base[x] = base[cells[x]].mean(axis=1)
    con = {'I = (C-B)-(D-A)': base.C - base.B - base.D + base.A, 'C-B (joint FT | pretrained)': base.C - base.B,
           'D-A (joint FT | not pretrained)': base.D - base.A, 'B-A (pretraining | Korea-only FT)': base.B - base.A,
           'C-D (pretraining | joint FT)': base.C - base.D, 'P main = ((B-A)+(C-D))/2': (base.B - base.A + base.C - base.D) / 2,
           'J main = ((D-A)+(C-B))/2': (base.D - base.A + base.C - base.B) / 2}
    for k, v in con.items(): base[k] = v
    rows = []
    for b in [4, 8]:
        ser = {(k, p): (k, None if p == 'all' else base['phase_0.50'].eq(p)) for k in con for p in ['all'] + PH}
        dr = BL.boot(base, {f'{a}|{p}': v for (a, p), v in ser.items()}, b, seed=8800 + b)
        for (k, p), (col, mk) in ser.items():
            est = BL.macro(base if mk is None else base[mk], col)
            rows.append(BL.summarize(k, est, *dr[f'{k}|{p}'], dict(condition=COND, design=label, phase=p, block_weeks=b)))
    lv = {x: BL.macro(base, x) for x in 'ABCD'}
    return rows, dict(condition=COND, design=label, **lv)
rows = []; levels = []
FAM = {'mae': dict(A='c4', B={'big': 'c4', 'bignh': 'c5'}, C={'big': 'c6', 'bignh': 'c7'}),
       'pinball': dict(A='c0', B={'big': 'c0', 'bignh': 'c1'}, C={'big': 'c2', 'bignh': 'c3'})}
for fam, g in FAM.items():
    sy = {'A': fixed('A', g['A'])}
    for src in ['big', 'bignh']:
        sy[f'B_{src}'] = fixed('B', g['B'][src]); sy[f'C_{src}'] = fixed('C', g['C'][src]); sy[f'D_{src}'] = fixed('D', g['C'][src])
    r, l = analyse(sy, dict(A=['A'], B=['B_big', 'B_bignh'], C=['C_big', 'C_bignh'], D=['D_big', 'D_bignh']), f'fixed_{fam}_avg'); rows += r; levels.append(l)
    for src in ['big', 'bignh']:
        r, l = analyse(sy, dict(A=['A'], B=[f'B_{src}'], C=[f'C_{src}'], D=[f'D_{src}']), f'fixed_{fam}_{src}'); rows += r; levels.append(l)
sy = {'A': select('A', ['c0', 'c4']), 'B': select('B', ['c0', 'c1', 'c4', 'c5']), 'C': select('C', ['c2', 'c3', 'c6', 'c7']), 'D': select('D', ['c2', 'c3', 'c6', 'c7'])}
r, l = analyse(sy, {x: [x] for x in 'ABCD'}, 'selection_matched'); rows += r; levels.append(l)
pd.DataFrame(rows).to_csv(OUT / f'interaction_{COND}.csv', index=False); pd.DataFrame(levels).to_csv(OUT / f'cells_{COND}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
d = pd.DataFrame(rows); print(pd.DataFrame(levels).round(4).to_string(index=False))
print(d[(d.block_weeks == 4) & d.phase.isin(['all', 'rising'])][['design', 'contrast', 'phase', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
