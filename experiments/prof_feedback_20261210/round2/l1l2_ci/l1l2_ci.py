"""95% CIs for the L1/L2 evaluation-bias experiment (l1_l2_full_corpus_20261202; files read only).
L1 = same-week information blended into the input ((4 y[t-1] + 3 y[t])/7), L2 = no publication delay (y[t]).
Korea persistence and Korea neural: paired MBB over origins within season (blocks 4/8, 2,000 reps; bootlib).
External persistence (59 countries / 69 systems, one season each):
  (a) time-block MBB within every system, countries fixed (conditional on the country set);
  (b) country resampling (59 countries with replacement, point estimates), i.e. variation over countries.
Contrasts: condition - reference (negative = optimistic evaluation lowers sMAE); relative change in %."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1]))
import numpy as np, pandas as pd, bootlib as BL
L = H.parents[2] / 'l1_l2_full_corpus_20261202'; OUT = H / 'results'; OUT.mkdir(exist_ok=True)
CONDS = ['L1', 'L2', 'L1+L2']; rows = []
# ---------- Korea persistence
k = pd.read_csv(L / 'korea_paired_points.csv', parse_dates=['date', 'origin'])
for c in ['reference'] + CONDS: k[f'ae_{c}'] = (k[c] - k.y_true).abs() / k.sd
for c in CONDS: k[f'd_{c}'] = k[f'ae_{c}'] - k.ae_reference
k['season'] = k.fold
ref = BL.macro(k, 'ae_reference')
for b in [4, 8]:
    ser = {**{f'd_{c}': (f'd_{c}', None) for c in CONDS}, 'ref': ('ae_reference', None)}
    dr = BL.boot(k, ser, b, seed=7100 + b)
    for c in CONDS:
        est = BL.macro(k, f'd_{c}'); x, cm = dr[f'd_{c}']
        r = BL.summarize(f'{c} - reference', est, x, cm, dict(target='Korea persistence', block_weeks=b))
        rel = 100 * x / dr['ref'][0]
        r.update(rel_pct=100 * est / ref, rel_lower95=np.quantile(rel, .025), rel_upper95=np.quantile(rel, .975)); rows.append(r)
# ---------- Korea neural (P0 no delay vs P1b 1-week delay)
n = pd.read_csv(L / 'neural_paired_predictions.csv', parse_dates=['date'])
n['origin'] = n.date - pd.to_timedelta(7 * n.horizon, 'D'); n['ae'] = (n.y_pred - n.y_true).abs() / n.sd
n['sys'] = n.model + '|' + n.output
KEY = ['fold', 'age_group', 'horizon', 'date']
w = n.pivot_table(index=KEY + ['origin'], columns=['sys', 'protocol'], values='ae').reset_index()
w.columns = ['|'.join(c).strip('|') if isinstance(c, tuple) else c for c in w.columns]; w['season'] = w.fold
systems = sorted(n.sys.unique())
for s in systems: w[f'delay|{s}'] = w[f'{s}|P1b_realtime'] - w[f'{s}|P0_hindcast']
others = [s for s in systems if not s.startswith('PP-Former')]
for s in others: w[f'dd|{s}'] = w[f'delay|{s}'] - w['delay|PP-Former|raw']
for b in [4, 8]:
    ser = {f'delay|{s}': (f'delay|{s}', None) for s in systems}
    ser.update({f'dd|{s}': (f'dd|{s}', None) for s in others})
    ser.update({f'p0|{s}': (f'{s}|P0_hindcast', None) for s in systems})
    dr = BL.boot(w, ser, b, seed=7200 + b)
    for s in systems:
        est = BL.macro(w, f'delay|{s}'); x, cm = dr[f'delay|{s}']
        r = BL.summarize(f'{s}: 1-week delay - no delay', est, x, cm, dict(target='Korea neural L2', block_weeks=b))
        rel = 100 * x / dr[f'p0|{s}'][0]
        r.update(rel_pct=100 * est / BL.macro(w, f'{s}|P0_hindcast'), rel_lower95=np.quantile(rel, .025), rel_upper95=np.quantile(rel, .975)); rows.append(r)
    for s in others:
        est = BL.macro(w, f'dd|{s}'); x, cm = dr[f'dd|{s}']
        rows.append(BL.summarize(f'delay effect: {s} - PP-Former|raw', est, x, cm, dict(target='Korea neural L2 (difference in delay effect)', block_weeks=b)))
# ---------- External persistence
e = pd.read_csv(L / 'external_paired_points.csv', parse_dates=['date', 'origin'])
for c in ['reference'] + CONDS: e[f'ae_{c}'] = (e[c] - e.y_true).abs() / e.sd
for c in CONDS: e[f'd_{c}'] = e[f'ae_{c}'] - e.ae_reference
def sys_score(d, col): return d.groupby(['country', 'system', 'horizon'])[col].mean().groupby(['country', 'system']).mean().groupby('country').mean()
pt = {c: sys_score(e, f'd_{c}') for c in CONDS}; pref = sys_score(e, 'ae_reference')
countries = sorted(e.country.unique()); assert len(countries) == 59
for b in [4, 8]:
    draws = {c: [] for c in CONDS + ['reference']}
    for i, cn in enumerate(countries):
        g = e[e.country == cn]
        ser = {**{c: (f'd_{c}', None) for c in CONDS}, 'reference': ('ae_reference', None)}
        dr = BL.boot(g, ser, b, seed=7300 + 97 * i + b, season='system', cells=('horizon',))
        for c in ser: draws[c].append(dr[c][0])
    ref_d = np.nanmean(np.vstack(draws['reference']), 0)
    for c in CONDS:
        x = np.nanmean(np.vstack(draws[c]), 0); est = float(pt[c].mean())
        r = BL.summarize(f'{c} - reference', est, x, np.ones(len(x), bool), dict(target='External persistence (59 countries), time-block within system', block_weeks=b))
        rel = 100 * x / ref_d; r.update(rel_pct=100 * est / pref.mean(), rel_lower95=np.quantile(rel, .025), rel_upper95=np.quantile(rel, .975)); rows.append(r)
rng = np.random.default_rng(7400)
ix = rng.integers(0, 59, size=(2000, 59))
for c in CONDS:
    v = pt[c].to_numpy(); rv = pref.to_numpy(); x = v[ix].mean(1)
    r = BL.summarize(f'{c} - reference', float(v.mean()), x, np.ones(2000, bool), dict(target='External persistence (59 countries), country resampling', block_weeks=None))
    rel = 100 * x / rv[ix].mean(1); r.update(rel_pct=100 * v.mean() / rv.mean(), rel_lower95=np.quantile(rel, .025), rel_upper95=np.quantile(rel, .975),
                                            countries_improved=int((v < 0).sum())); rows.append(r)
res = pd.DataFrame(rows); res.to_csv(OUT / 'l1l2_intervals.csv', index=False)
pd.set_option('display.width', 250)
print(res[['target', 'contrast', 'block_weeks', 'estimate', 'lower95', 'upper95', 'rel_pct', 'rel_lower95', 'rel_upper95', 'ci_excludes_0']].round(4).to_string(index=False))
