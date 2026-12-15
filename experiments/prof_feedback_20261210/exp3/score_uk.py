"""Score Exp 3 England: arms B (paper 1-week), C/D (UKHSA release timing; final / as-released values), *_same.
All test origins and the winter reporting period only (origins Oct-May, when weekly RCGP ILI is published)."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import numpy as np, pandas as pd, bootlib as BL
P = H.parents[1]; OUT = H / 'results'
e = pd.read_csv(OUT / 'uk_ensemble_predictions.csv', parse_dates=['origin', 'date']); e = e[e.arm != 'B_check']
panel = pd.read_csv(P / 'external_six_models_20261123/inputs/UK/kr_weekly_panel.csv', parse_dates=['date']).set_index('date').ili
v = pd.read_csv(OUT / 'uk_vintages.csv', parse_dates=['release_date', 'date']).sort_values(['release_date', 'file'])
av = pd.read_csv(OUT / 'uk_origin_availability.csv', parse_dates=['origin', 'latest_week'])
tm = e[(e.arm == 'B') & (e.model == 'PP-Former')][['origin', 'horizon', 'date', 'season', 'y_true', 'sd']]; W = pd.Timedelta(weeks=1); pers = []
for arm in ['B', 'C', 'D', 'C_same', 'D_same']:
    vals = []
    for r in tm.itertuples():
        if arm == 'B': vals.append(panel[r.origin - W]); continue
        same = arm.endswith('same'); wk = av[(av.origin == r.origin) & (av.boundary == ('same_day' if same else 'strict'))].latest_week.iloc[0]
        if arm.startswith('C'): vals.append(panel[wk]); continue
        issue = r.origin + pd.Timedelta(days=3); el = v[(v.release_date.le(issue) if same else v.release_date.lt(issue)) & (v.date == wk)]
        vals.append(float(el.ili.iloc[-1]))
    pers.append(tm.assign(y_pred=vals, arm=arm, model='Persistence'))
d = pd.concat([e, *pers], ignore_index=True); d['ae'] = (d.y_pred - d.y_true).abs() / d.sd; d['age_group'] = 'total'
d['winter'] = d.origin.dt.month.isin([10, 11, 12, 1, 2, 3, 4, 5])
d.to_csv(OUT / 'uk_scored_points.csv', index=False)
rows = []
for sub, g0 in [('all origins', d), ('winter origins (Oct-May)', d[d.winter])]:
    for (arm, m), g in g0.groupby(['arm', 'model']):
        rows.append(dict(subset=sub, arm=arm, model=m, smae=BL.macro(g, 'ae'), n=len(g)))
S = pd.DataFrame(rows); S['rank'] = S.groupby(['subset', 'arm']).smae.rank(method='min').astype(int); S.to_csv(OUT / 'uk_arm_scores.csv', index=False)
wide = d.pivot_table(index=['origin', 'horizon', 'date', 'season', 'age_group', 'winter'], columns=['arm', 'model'], values='ae').reset_index()
wide.columns = ['_'.join(c).strip('_') if isinstance(c, tuple) else c for c in wide.columns]
ci = []
for sub in ['all origins', 'winter origins (Oct-May)']:
    w = wide if sub == 'all origins' else wide[wide.winter]
    w = w.copy(); ser = {}
    for m in sorted(d.model.unique()):
        for a, b in [('C', 'B'), ('D', 'C'), ('D', 'B'), ('C_same', 'B'), ('D_same', 'B')]:
            k = f'{m}: {a} - {b}'; w[k] = w[f'{a}_{m}'] - w[f'{b}_{m}']; ser[k] = (k, None)
    for arm in ['B', 'C', 'D', 'C_same', 'D_same']:
        for m in ['Persistence']:
            k = f'{arm}: PP-Former - {m}'; w[k] = w[f'{arm}_PP-Former'] - w[f'{arm}_{m}']; ser[k] = (k, None)
    for block in [4, 8]:
        dr = BL.boot(w, ser, block, seed=20261210 + block)
        for k in ser: ci.append(BL.summarize(k, BL.macro(w, k), *dr[k], dict(subset=sub, block_weeks=block)))
ci = pd.DataFrame(ci); ci.to_csv(OUT / 'uk_contrasts.csv', index=False)
# revision size: first-released vs current panel values, test-period weeks
first = v.drop_duplicates('date', keep='first').set_index('date')
wk = sorted(set(d.date) | set(d.origin)); fr = first.reindex(wk).ili; fin = panel.reindex(wk)
rev = pd.DataFrame(dict(first_release=fr, final=fin)).dropna(); rev['abs_rev'] = (rev['final'] - rev['first_release']).abs()
rev.to_csv(OUT / 'uk_first_vs_final.csv')
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
print(S.pivot_table(index=['subset', 'model'], columns='arm', values='smae').round(4)); print(S.pivot_table(index=['subset', 'model'], columns='arm', values='rank'))
print(ci[ci.block_weeks == 4][['subset', 'contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
print('revision weeks', len(rev), 'mean |final-first|', rev.abs_rev.mean().round(3), 'share changed', (rev.abs_rev > 1e-9).mean().round(3), 'mean final', rev.final.mean().round(2))
