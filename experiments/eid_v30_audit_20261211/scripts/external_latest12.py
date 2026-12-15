"""External 5 regions (TW, CH, UK, FR, PT; test seasons 2024-25, 2025-26): PP-Former minus each of the other 11 methods
Neural predictions: external_six_models_20261123/summary/test_predictions.csv (no weather input, so the
origin-/completed-week weather distinction does not apply). Baselines: prof_feedback_20261210/round2/baselines/results/baseline_points.csv.gz.
Per region paired block bootstrap over origins within season (bootlib), MBB/CBB x 4/8 weeks, 2,000 reps.
5-region mean = equal-weight mean of regional sMAE; its CI = mean of regional replicates (regions fixed)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; PF = ROOT / 'prof_feedback_20261210'; sys.path.insert(0, str(PF))
import bootlib as BL
OUT = Path(__file__).resolve().parents[1] / 'csv'
b = pd.read_csv(PF / 'round2/baselines/results/baseline_points.csv.gz', low_memory=False, parse_dates=['date', 'origin']); b['age_group'] = b.age_group.astype(str)
ext = pd.read_csv(ROOT / 'external_six_models_20261123/summary/test_predictions.csv', parse_dates=['date', 'origin']); ext['age_group'] = ext.age_group.astype(str)
KEYX = ['age_group', 'horizon', 'date']; REG = ['TW', 'CH', 'UK', 'FR', 'PT']
NEU = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
BAS = ['Persistence', 'Seasonal naive', 'Climatology', 'AR (log)', 'Seasonal AR', 'Analog']
LABEL = {'Climatology': 'Historical seasonal mean', 'AR (log)': 'Log-scale AR'}
ALL = NEU + BAS; COMP = [m for m in ALL if m != 'PP-Former']
BOOTS = [('mbb', 4), ('mbb', 8), ('cbb', 4), ('cbb', 8)]
point, draws, npts = {}, {}, {}
for i, r in enumerate(REG):
    base = None
    for m in ALL:
        g = ext[(ext.fold == r) & (ext.model == m)].assign(ae=lambda v: (v.y_pred - v.y_true).abs() / v.sd) if m in NEU else b[(b.region == r) & (b.method == m)]
        z = g[KEYX + ['season', 'origin', 'y_true', 'sd', 'ae']].rename(columns={'ae': m, 'y_true': f'y_{m}', 'sd': f'sd_{m}'})
        base = z if base is None else base.merge(z[KEYX + [m, f'y_{m}', f'sd_{m}']], on=KEYX, validate='one_to_one')
    yc = base[[f'y_{m}' for m in ALL]]; sc = base[[f'sd_{m}' for m in ALL]]
    assert (yc.max(1) - yc.min(1)).abs().max() < 1e-9 and (sc.max(1) - sc.min(1)).abs().max() < 1e-9
    npts[r] = len(base)
    for m in ALL: point[(r, m)] = BL.macro(base, m)
    for c in COMP: base[f'd|{c}'] = base['PP-Former'] - base[c]; point[(r, f'd|{c}')] = BL.macro(base, f'd|{c}')
    for j, (kind, blk) in enumerate(BOOTS):
        dr = BL.boot(base, {c: (f'd|{c}', None) for c in COMP}, blk, 2000, seed=41000 + 100 * i + j, kind=kind)
        for c in COMP: draws[(r, kind, blk, c)] = dr[c][0]
rows = []
for r in REG + ['5-region mean']:
    for c in COMP:
        if r == '5-region mean':
            pp = np.mean([point[(x, 'PP-Former')] for x in REG]); cs = np.mean([point[(x, c)] for x in REG]); dif = pp - cs
        else:
            pp, cs, dif = point[(r, 'PP-Former')], point[(r, c)], point[(r, f'd|{c}')]
        row = dict(region=r, comparator=LABEL.get(c, c), n_points=npts.get(r, sum(npts.values())), pp_smae=pp, comparator_smae=cs, difference=dif)
        for kind, blk in BOOTS:
            x = np.mean([draws[(q, kind, blk, c)] for q in REG], 0) if r == '5-region mean' else draws[(r, kind, blk, c)]
            tag = f'{"moving" if kind == "mbb" else "circular"}_{blk}w'
            row[f'{tag}_lower'] = float(np.quantile(x, .025)); row[f'{tag}_upper'] = float(np.quantile(x, .975))
            row[f'{tag}_excludes0'] = bool(row[f'{tag}_lower'] > 0 or row[f'{tag}_upper'] < 0)
        rows.append(row)
D = pd.DataFrame(rows); D.to_csv(OUT / 'external_12model_paired_comparisons.csv', index=False)
lv = pd.DataFrame([dict(region=r, model=LABEL.get(m, m), smae=point[(r, m)]) for r in REG for m in ALL])
lv = pd.concat([lv, lv.groupby('model', as_index=False).smae.mean().assign(region='5-region mean')], ignore_index=True)
lv['rank12'] = lv.groupby('region').smae.rank(method='min'); lv.to_csv(OUT / 'external_12model_smae.csv', index=False)
pd.set_option('display.width', 250)
print(lv.pivot(index='model', columns='region', values='smae').round(4).sort_values('5-region mean'))
print(D[D.region == '5-region mean'].drop(columns=[c for c in D if c.endswith('excludes0')]).round(4).to_string(index=False))
print(D.groupby('region')[[c for c in D if c.endswith('excludes0')]].sum())
