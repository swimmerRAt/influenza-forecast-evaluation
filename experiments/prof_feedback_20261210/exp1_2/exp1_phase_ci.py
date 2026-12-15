"""Exp 1 (feedback 3): paired MBB 95% CIs for component-removal effects by epidemic phase, and for the
between-phase differences (rising-stable, rising-falling, stable-falling). Components: multinational
training (Korea-only arm) and peak-preserving pooling (nopeak arm). Primary: paper predictions, phase q=0.50,
MBB blocks 4 and 8, 2,000 replicates. Sensitivity: circular blocks, q=0.33/0.67, weather-lag retrains."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import numpy as np, pandas as pd
import korea_preds as K, bootlib as BL
OUT = H / 'results'; OUT.mkdir(exist_ok=True)
ctx = K.phases(); PH = ['rising', 'stable', 'falling']
COMP = {'korea_only': 'Multinational training removed (Korea only)', 'nopeak': 'Peak-preserving pooling removed'}
rows = []; points = []
for cond in ['paper', 'nolag', 'lag']:
    full = K.system('reference', cond=cond)
    for arm, label in COMP.items():
        var = K.system(arm, cond=cond)
        d = full[K.KEY + ['origin', 'season', 'y_true', 'sd', 'ae']].merge(
            var[K.KEY + ['y_true', 'ae']].rename(columns={'ae': 'ae_removed', 'y_true': 'yt2'}), on=K.KEY, validate='one_to_one')
        assert np.allclose(d.y_true, d.yt2)
        d = d.merge(ctx, on=K.KEY, validate='one_to_one'); assert len(d) == 4690
        d['delta'] = d.ae_removed - d.ae
        if cond == 'paper': points.append(d.assign(component=arm))
        for q in (['0.33', '0.50', '0.67'] if cond == 'paper' else ['0.50']):
            col = f'phase_{q}'
            masks = {'all': None, **{p: d[col].eq(p) for p in PH}}
            est = {p: BL.macro(d if m is None else d[m], 'delta') for p, m in masks.items()}
            lvl = {p: (BL.macro(d if m is None else d[m], 'ae'), BL.macro(d if m is None else d[m], 'ae_removed')) for p, m in masks.items()}
            for kind in (['mbb', 'cbb'] if (cond == 'paper' and q == '0.50') else ['mbb']):
                for block in [4, 8]:
                    dr = BL.boot(d, {p: ('delta', m) for p, m in masks.items()}, block, seed=20261210 + block, kind=kind)
                    meta = dict(component=label, cond=cond, phase_q=q, bootstrap=kind, block_weeks=block)
                    for p in masks:
                        n = len(d) if masks[p] is None else int(masks[p].sum())
                        rows.append(BL.summarize(p, est[p], *dr[p], dict(meta, full_smae=lvl[p][0], removed_smae=lvl[p][1], n_points=n)))
                    for a, b in [('rising', 'stable'), ('rising', 'falling'), ('stable', 'falling')]:
                        rows.append(BL.summarize(f'{a}_minus_{b}', est[a] - est[b], dr[a][0] - dr[b][0], dr[a][1] & dr[b][1], meta))
r = pd.DataFrame(rows); r.to_csv(OUT / 'exp1_phase_intervals.csv', index=False)
pd.concat(points).to_csv(OUT / 'exp1_paired_points.csv', index=False)
pd.set_option('display.width', 250)
m = r[(r.cond == 'paper') & (r.phase_q == '0.50') & (r.bootstrap == 'mbb')]
print(m[['component', 'block_weeks', 'contrast', 'estimate', 'lower95', 'upper95', 'complete_share', 'ci_excludes_0']].round(4).to_string(index=False))
