"""Score Exp 3 Korea: arms A (P0-trained, no delay), B (paper 1-week), C/D (actual release timing; final/first-release
values), *_same (same-day bulletins allowed), D_wlag (D + prior-week weather). Paired MBB over the 24 origins."""
import sys, json; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import numpy as np, pandas as pd, bootlib as BL
P = H.parents[1]; OUT = H / 'results'
e = pd.read_csv(OUT / 'ensemble_predictions.csv', parse_dates=['origin', 'date'])
e = e[e.arm != 'B_check']
ORIG = sorted(e.origin.unique())
# A: L2 P0 models (trained and evaluated without reporting delay), same F4 locked recipe
lock = json.loads((P / 'matched_protocol_20261205/arms/l2_p0/selection_locked.json').read_text())['selections']
A = []
for r in lock:
    if r['fold'] != 'F4': continue
    ds = [pd.read_csv(P / 'matched_protocol_20261205/arms/l2_p0/jobs' / m / 'predictions.csv', parse_dates=['origin', 'date']) for m in r['members']]
    a = pd.concat([d[d.split == 'test'] for d in ds])
    a = a.groupby(['age_group', 'origin', 'horizon', 'date'], as_index=False).agg(y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
    A.append(a[a.origin.isin(ORIG)].assign(arm='A', model=r['model']))
A = pd.concat(A); assert (A.groupby('model').size() == 672).all()
# Persistence under each information set
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date']).set_index(['age_group', 'date']).ili
vint = pd.read_csv(P / 'kdca_replay_20261120/results/ili_vintages.csv', parse_dates=['date', 'posted_date'])
av = pd.read_csv(OUT / 'origin_availability.csv', parse_dates=['origin', 'latest_week'])
tmpl = e[(e.arm == 'B') & (e.model == 'PP-Former')][['age_group', 'origin', 'horizon', 'date', 'y_true', 'sd']]
W = pd.Timedelta(weeks=1); pers = []
def vint_value(age, week, origin, same):
    issue = origin + pd.Timedelta(days=3); v = vint[(vint.age_group == age) & (vint.date == week)]
    v = v[v.posted_date.le(issue) if same else v.posted_date.lt(issue)].sort_values(['posted_date', 'issue'])
    return float(v.ili.iloc[-1])
for arm in ['A', 'B', 'C', 'D', 'C_same', 'D_same', 'D_wlag']:
    t = tmpl.copy(); vals = []
    for r in t.itertuples():
        if arm == 'A': vals.append(panel[(r.age_group, r.origin)])
        elif arm == 'B': vals.append(panel[(r.age_group, r.origin - W)])
        else:
            b = 'same_day' if arm.endswith('same') else 'strict'
            wk = av[(av.age_group == r.age_group) & (av.origin == r.origin) & (av.boundary == b)].latest_week.iloc[0]
            vals.append(panel[(r.age_group, wk)] if arm.startswith('C') else vint_value(r.age_group, wk, r.origin, arm.endswith('same')))
    pers.append(t.assign(y_pred=vals, arm=arm, model='Persistence'))
d = pd.concat([e, A, pd.concat(pers)], ignore_index=True)
d['ae'] = (d.y_pred - d.y_true).abs() / d.sd; d['season'] = 'F4'
d.to_csv(OUT / 'scored_points.csv', index=False)
S = d.groupby(['arm', 'model']).apply(lambda g: BL.macro(g, 'ae')).rename('smae').reset_index()
S['rank'] = S.groupby('arm').smae.rank(method='min').astype(int)
S.to_csv(OUT / 'korea_arm_scores.csv', index=False)
print(S.pivot(index='model', columns='arm', values='smae').round(4)); print(S.pivot(index='model', columns='arm', values='rank'))
wide = d.pivot_table(index=['age_group', 'origin', 'horizon', 'date', 'season'], columns=['arm', 'model'], values='ae').reset_index()
wide.columns = ['_'.join(c).strip('_') if isinstance(c, tuple) else c for c in wide.columns]
def col(arm, m): return f'{arm}_{m}'
rows = []
models = sorted(d.model.unique())
for block in [4, 8]:
    series = {}
    for m in models:
        for a, b in [('C', 'B'), ('D', 'C'), ('D', 'B'), ('C_same', 'B'), ('D_wlag', 'D'), ('B', 'A')]:
            if col(a, m) in wide and col(b, m) in wide:
                k = f'{m}: {a} - {b}'; wide[k] = wide[col(a, m)] - wide[col(b, m)]; series[k] = (k, None)
    for arm in ['A', 'B', 'C', 'D', 'C_same', 'D_same', 'D_wlag']:
        for m in ['Persistence', 'PatchTST']:
            if col(arm, m) in wide:
                k = f'{arm}: PP-Former - {m}'; wide[k] = wide[col(arm, 'PP-Former')] - wide[col(arm, m)]; series[k] = (k, None)
    dr = BL.boot(wide, series, block, seed=20261210 + block)
    for k in series:
        rows.append(BL.summarize(k, BL.macro(wide, k), *dr[k], dict(block_weeks=block)))
ci = pd.DataFrame(rows); ci.to_csv(OUT / 'korea_contrasts.csv', index=False)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(ci[ci.block_weeks == 4][['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
