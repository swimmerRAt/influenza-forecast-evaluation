"""Score the detection-rate timing replay (replay_dr.py; or analysis/replay_lagw.py with argument 'lagw'): F4, 24 origins x 7 ages x 4
horizons = 672 points; macro sMAE over (age x horizon) cells; paired MBB over origins (blocks 4/8, 2,000 reps).
Persistence under each availability rule is taken from exp3 (it does not use the detection rate)."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; sys.path.insert(0, str(R))
import pandas as pd, numpy as np, bootlib as BL
which = sys.argv[1] if len(sys.argv) > 1 else 'paper'
src = H / 'results/ensemble_predictions.csv' if which == 'paper' else R / 'round2/analysis/results_lagw/ensemble_predictions.csv'
e = pd.read_csv(src, parse_dates=['date', 'origin']); e['ae'] = (e.y_pred - e.y_true).abs() / e.sd; e['season'] = 'F4'
w = e.pivot_table(index=['age_group', 'horizon', 'date', 'origin', 'season'], columns=['model', 'arm'], values='ae')
w.columns = [f'{m}|{a}' for m, a in w.columns]; w = w.reset_index()
ex3 = pd.read_csv(R / 'exp3/results/korea_arm_scores.csv')
arms = [a for a in ['B', 'D', 'D_dr', 'D_dr_same'] if any(c.endswith('|' + a) for c in w.columns)]
models = sorted(e.model.unique())
lv = pd.DataFrame([dict(model=m, arm=a, smae=BL.macro(w, f'{m}|{a}')) for m in models for a in arms])
lv = pd.concat([lv, ex3[(ex3.model == 'Persistence') & ex3.arm.isin(['B', 'D', 'D_same'])][['model', 'arm', 'smae']]])
con = {}
for m in models:
    con[f'{m}: D_dr - D (detection rate also at the real cutoff)'] = (f'{m}|D_dr', f'{m}|D')
    con[f'{m}: D_dr - B (real cutoff for ILI and detection rate vs paper)'] = (f'{m}|D_dr', f'{m}|B')
for k, (a, b) in con.items(): w[k] = w[a] - w[b]
rows = []
for blk in [4, 8]:
    dr = BL.boot(w, {k: (k, None) for k in con}, blk, seed=1200 + blk)
    for k in con: rows.append(BL.summarize(k, BL.macro(w, k), *dr[k], dict(block_weeks=blk, models=which)))
C = pd.DataFrame(rows); out = H / f'replay_scores_{which}.csv'; lv.to_csv(out, index=False); C.to_csv(H / f'replay_contrasts_{which}.csv', index=False)
pd.set_option('display.width', 220)
print(lv.pivot(index='model', columns='arm', values='smae').round(4)); print(C[C.block_weeks == 4][['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
