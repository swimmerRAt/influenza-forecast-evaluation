"""Paired moving-block bootstrap over forecast origins (shared by Exp 1, 2, 4).

Unit of resampling: forecast-origin week within one evaluation season. All ages and horizons that share an
origin move together, and every series/phase in one call uses the same resampled origins (so differences
between phases or between models are paired).
Statistic: the paper's macro sMAE = mean over seasons of the mean over (age, horizon) cells of the mean
point error. In a replicate, a cell that receives no point of a given phase is dropped from that season's
average (available-cell macro, the same rule `groupby().mean()` applies to the point estimate); the share of
replicates in which every original cell was present is reported as `complete_share`.
Blocks: 'mbb' = Kunsch moving blocks without wrap (start uniform on 0..n-b); 'cbb' = circular blocks.
"""
import numpy as np, pandas as pd

def _index(n, block, reps, rng, kind):
    nb = int(np.ceil(n / block))
    if kind == 'mbb':
        starts = rng.integers(0, max(n - block, 0) + 1, size=(reps, nb))
        ix = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    else:
        starts = rng.integers(0, n, size=(reps, nb))
        ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    return ix

def macro(d, col, season='season', cells=('age_group', 'horizon')):
    return float(d.groupby([season, *cells])[col].mean().groupby(season).mean().mean())

def boot(d, series, block, reps=2000, seed=0, kind='mbb', season='season', cells=('age_group', 'horizon'), origin='origin'):
    """d: one row per point. series: dict name -> (value_column, boolean mask Series or None).
    Returns dict name -> (replicate array, complete flag array)."""
    rng = np.random.default_rng(seed)
    cells = list(cells)
    out = {k: np.zeros(reps) for k in series}; nseas = {k: np.zeros(reps) for k in series}
    complete = {k: np.ones(reps, bool) for k in series}
    for s, g in d.groupby(season, sort=True):
        g = g.copy(); g[origin] = pd.to_datetime(g[origin])
        cal = pd.date_range(g[origin].min(), g[origin].max(), freq='7D'); n = len(cal)
        assert set(g[origin]) <= set(cal)
        ix = _index(n, block, reps, rng, kind)
        for k, (col, mask) in series.items():
            sub = g if mask is None else g[mask.loc[g.index]]
            if sub.empty: continue
            pv = sub.pivot_table(index=origin, columns=cells, values=col, aggfunc='mean').reindex(cal)
            a = pv.to_numpy()[ix]                          # reps x n x C
            cnt = np.isfinite(a).sum(1); tot = np.nansum(a, 1)
            cm = np.divide(tot, cnt, out=np.full(cnt.shape, np.nan), where=cnt > 0)
            present = cnt > 0
            sv = np.divide(np.nansum(cm, 1), present.sum(1), out=np.full(reps, np.nan), where=present.sum(1) > 0)
            ok = np.isfinite(sv)
            out[k] += np.where(ok, sv, 0); nseas[k] += ok
            complete[k] &= present.all(1)
    return {k: (out[k] / np.where(nseas[k] > 0, nseas[k], np.nan), complete[k]) for k in series}

def summarize(name, est, draws, complete, extra=None):
    v = draws[np.isfinite(draws)]
    r = dict(contrast=name, estimate=est, lower95=float(np.quantile(v, .025)), upper95=float(np.quantile(v, .975)),
             boot_se=float(np.std(v, ddof=1)), share_draws_le0=float((v <= 0).mean()), share_draws_ge0=float((v >= 0).mean()),
             valid_replicates=int(len(v)), complete_share=float(complete[np.isfinite(draws)].mean()))
    r['ci_excludes_0'] = bool(r['lower95'] > 0 or r['upper95'] < 0)
    if extra: r.update(extra)
    return r
