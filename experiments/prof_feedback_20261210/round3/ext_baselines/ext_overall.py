"""External 5 regions: overall (equal-weight 5-region mean, as Table IX) sMAE of all 12 methods (6 neural, 6 baselines)
with 95% CIs, and paired contrasts PP-Former - every other method, per region and for the 5-region mean.
Per region: paired MBB over origins within season (blocks 4/8, 2,000 reps; bootlib); the same resampled origins for all methods.
5-region mean: regions resampled independently, replicate = mean of the 5 regional replicates (regions fixed)."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL
b = pd.read_csv(R / 'round2/baselines/results/baseline_points.csv.gz', low_memory=False, parse_dates=['date', 'origin']); b['age_group'] = b.age_group.astype(str)
ext = pd.read_csv(P / 'external_six_models_20261123/summary/test_predictions.csv', parse_dates=['date', 'origin']); ext['age_group'] = ext.age_group.astype(str)
KEYX = ['age_group', 'horizon', 'date']; REG = ['TW', 'CH', 'UK', 'FR', 'PT']
NEU = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']; BAS = sorted(b.method.unique())
ALL = NEU + BAS
CON = {f'PP-Former - {m}': ('PP-Former', m) for m in ALL if m != 'PP-Former'}
rows = []; draws = {blk: {} for blk in [4, 8]}; point = {}
for i, r in enumerate(REG):
    base = None
    for m in ALL:
        g = ext[(ext.fold == r) & (ext.model == m)].assign(ae=lambda v: (v.y_pred - v.y_true).abs() / v.sd) if m in NEU else b[(b.region == r) & (b.method == m)]
        z = g[KEYX + ['season', 'origin', 'ae']].rename(columns={'ae': m})
        base = z if base is None else base.merge(z[KEYX + [m]], on=KEYX, validate='one_to_one')
    for k, (a, c) in CON.items(): base[k] = base[a] - base[c]
    cols = ALL + list(CON)
    for col in cols: point[(r, col)] = BL.macro(base, col)
    for blk in [4, 8]:
        dr = BL.boot(base, {c: (c, None) for c in cols}, blk, seed=9500 + blk + 17 * i)
        for col in cols:
            draws[blk][(r, col)] = dr[col][0]
            rows.append(BL.summarize(col, point[(r, col)], *dr[col], dict(region=r, block_weeks=blk, n_points=len(base))))
for blk in [4, 8]:
    for col in ALL + list(CON):
        x = np.mean([draws[blk][(r, col)] for r in REG], 0); est = float(np.mean([point[(r, col)] for r in REG]))
        rows.append(BL.summarize(col, est, x, np.ones(len(x), bool), dict(region='5-region mean', block_weeks=blk)))
C = pd.DataFrame(rows); C['kind'] = np.where(C.contrast.isin(ALL), 'level', 'contrast')
C.to_csv(H / 'external_overall_with_ci.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
lv = C[(C.kind == 'level') & (C.block_weeks == 4)]
t = lv.assign(v=lv.estimate.map('{:.4f}'.format) + ' (' + lv.lower95.map('{:.3f}'.format) + '–' + lv.upper95.map('{:.3f}'.format) + ')').pivot(index='contrast', columns='region', values='v')
t = t.loc[lv[lv.region == '5-region mean'].sort_values('estimate').contrast, REG + ['5-region mean']]; print(t.to_string())
ct = C[(C.kind == 'contrast') & (C.block_weeks == 4)]
print(ct[ct.region == '5-region mean'][['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
