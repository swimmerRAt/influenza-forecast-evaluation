"""Paired MBB CIs (origins within region-season; blocks 4/8; 2,000 reps) for the external alarm evaluation.
Aggregation identical to the point table: rates pooled within region-season, then mean over the 10 region-seasons."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1]))
import numpy as np, pandas as pd, bootlib as BL
T = pd.read_csv(H / 'results/external_decisions.csv.gz', parse_dates=['date', 'origin'])
T['grp'] = T.region + '_' + T.season.astype(str)
M = ['Observed', 'Persistence', 'PP-Former', 'PatchTST']
W = T.pivot_table(index=['grp', 'origin', 'age_group', 'horizon', 'event'], columns='model', values='alarm').reset_index()
def pooled(block, reps=2000, seed=0):
    rng = np.random.default_rng(seed); per = []
    for g_, g in W.groupby('grp'):
        cal = pd.date_range(g.origin.min(), g.origin.max(), freq='7D'); n = len(cal); pos = {d: i for i, d in enumerate(cal)}
        ix = BL._index(n, block, reps, rng, 'mbb'); w = np.zeros((reps, n))
        np.add.at(w, (np.repeat(np.arange(reps), ix.shape[1]), ix.ravel()), 1); wt = w[:, g.origin.map(pos).to_numpy()]
        ev = g.event.to_numpy(bool); out = {}
        for m in M:
            a = g[m].to_numpy(float)
            out[m] = dict(sens=(wt[:, ev] @ a[ev]) / wt[:, ev].sum(1), fpr=(wt[:, ~ev] @ a[~ev]) / wt[:, ~ev].sum(1))
        per.append(out)
    return {m: {k: np.nanmean(np.vstack([p[m][k] for p in per]), 0) for k in ['sens', 'fpr']} for m in M}
pt = {m: T[T.model == m].groupby('grp').apply(lambda x: pd.Series(dict(sens=x[x.event].alarm.mean(), fpr=x[~x.event].alarm.mean())), include_groups=False).mean() for m in M}
rows = []
for b in [4, 8]:
    bt = pooled(b, seed=5500 + b)
    for comp in ['Observed', 'Persistence']:
        for k, lab in [('sens', 'sensitivity'), ('fpr', 'FPR')]:
            rows.append(BL.summarize(f'{lab}: PP-Former - {comp}', pt['PP-Former'][k] - pt[comp][k], bt['PP-Former'][k] - bt[comp][k],
                                     np.ones(2000, bool), dict(block_weeks=b, data='external 5 regions x 2 seasons')))
r = pd.DataFrame(rows); r.to_csv(H / 'results/external_classification_contrasts.csv', index=False)
print(r[r.block_weeks == 4][['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(3).to_string(index=False))
