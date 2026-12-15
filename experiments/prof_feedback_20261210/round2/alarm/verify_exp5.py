"""Independent check of the Exp 5 alarm aggregation (prof_feedback_20261210/exp5; its outputs are read only).
1. Multipliers: exact order-statistic solution of the L4 rule (smallest m with calibration FPR <= 0.15) vs the bisection.
2. Weekly classification recomputed from the raw prediction file with separate code, in three aggregations:
   fold-pooled  : rates pooled within fold (season), then mean of the 4 folds   (Exp 5 table)
   cell-macro   : rates within age x horizon cell, mean over cells, then folds  (Exp 5 CI table)
   micro        : all test points pooled
   plus the full confusion counts.
3. CIs on the SAME aggregation as the point table (fold-pooled ratio), paired MBB over origins (blocks 4/8, 2,000 reps).
4. Onsets recomputed from the weekly panel series instead of the test-key table."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL
OUT = H / 'results'; E5 = R / 'exp5/results'
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
raw = pd.read_csv(P / 'matched_protocol_20261205/baseline_predictions.csv', parse_dates=['date', 'origin'])
q = pd.read_csv(P / 'matched_protocol_20261205/l4/decisions.csv')[['fold', 'age_group', 'q75']].drop_duplicates()
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date'])
ili = panel.set_index(['age_group', 'date']).ili
pp = raw[(raw.model == 'PP-Former') & raw.split.isin(['cal', 'test'])]
lat = pp.assign(y_pred=[ili[(a, o - pd.Timedelta(days=7))] for a, o in zip(pp.age_group, pp.origin)])
X = pd.concat([raw[raw.model.isin(['PP-Former', 'PatchTST']) & raw.split.isin(['cal', 'test'])],
               lat.assign(model='Persistence'), lat.assign(model='Observed')])[KEY + ['origin', 'y_true', 'y_pred', 'model']]
X = X.merge(q, on=['fold', 'age_group']); X['event'] = X.y_true >= X.q75
# 1. exact multipliers
rows = []
for (f, m), g in X[X.split == 'cal'].groupby(['fold', 'model']):
    if m == 'Observed': rows.append(dict(fold=f, model=m, m_exact=1.0)); continue
    r = np.sort((g.y_pred / g.q75)[~g.event].to_numpy())[::-1]; k = int(np.floor(.15 * len(r)))
    rows.append(dict(fold=f, model=m, m_exact=float(np.clip(r[k], .2, 5)), n_nonevent=len(r), allowed_false_alarms=k))
mx = pd.DataFrame(rows).merge(pd.read_csv(E5 / 'multipliers.csv'), on=['fold', 'model'])
mx['abs_diff'] = (mx.m_exact - mx.multiplier).abs(); mx.to_csv(OUT / 'check_multipliers.csv', index=False)
# 2. classification from scratch
T = X[X.split == 'test'].merge(mx[['fold', 'model', 'm_exact']], on=['fold', 'model'])
T['alarm'] = T.y_pred >= T.m_exact * T.q75
old = pd.read_csv(E5 / 'test_decisions.csv', parse_dates=['date'])
cmp = T.merge(old[KEY + ['model', 'alarm']], on=KEY + ['model'], suffixes=('', '_exp5'), validate='one_to_one')
n_alarm_mismatch = int((cmp.alarm != cmp.alarm_exp5).sum())
ph = pd.read_csv(P / 'matched_protocol_20261205/summary/phase_context.csv', parse_dates=['date'])[KEY + ['phase_0.50']]
T = T.merge(ph, on=KEY)
cnt = T.assign(TP=T.alarm & T.event, FP=T.alarm & ~T.event, FN=~T.alarm & T.event, TN=~T.alarm & ~T.event) \
       .groupby(['model', 'fold'])[['TP', 'FP', 'FN', 'TN']].sum().reset_index()
cnt.to_csv(OUT / 'confusion_counts.csv', index=False)
def rates(g):
    return pd.Series(dict(sens=g[g.event].alarm.mean(), fpr=g[~g.event].alarm.mean(), ppv=g[g.alarm].event.mean(),
                          rising_det=g[g.event & g['phase_0.50'].eq('rising')].alarm.mean()))
agg = []
for m, g in T.groupby('model'):
    fp = g.groupby('fold').apply(rates, include_groups=False).mean()
    cm = g.groupby(['fold', 'age_group', 'horizon']).apply(rates, include_groups=False).groupby('fold').mean().mean()
    mi = rates(g)
    for name, v in [('fold-pooled (Exp5 table)', fp), ('cell-macro (Exp5 CI table)', cm), ('micro (all points pooled)', mi)]:
        agg.append(dict(model=m, aggregation=name, **v.to_dict()))
agg = pd.DataFrame(agg)
e5 = pd.read_csv(E5 / 'classification.csv'); e5 = e5[e5.horizon == 'all'].set_index('model')
chk = agg[agg.aggregation.str.startswith('fold')].set_index('model')
table_diff = float(np.nanmax([abs(chk.loc[m, 'sens'] - e5.loc[m, 'sensitivity']) + abs(chk.loc[m, 'fpr'] - e5.loc[m, 'fpr']) for m in chk.index]))
agg.to_csv(OUT / 'classification_by_aggregation.csv', index=False)
# 3. fold-pooled ratio bootstrap, paired over models
def boot_pooled(T, comps, block, reps=2000, seed=0):
    rng = np.random.default_rng(seed); res = {}
    W = T.pivot_table(index=['fold', 'origin', 'age_group', 'horizon', 'event', 'phase_0.50'], columns='model', values='alarm').reset_index()
    per = []
    for f, g in W.groupby('fold'):
        cal = pd.date_range(g.origin.min(), g.origin.max(), freq='7D'); n = len(cal)
        ix = BL._index(n, block, reps, rng, 'mbb'); pos = {d: i for i, d in enumerate(cal)}
        oi = g.origin.map(pos).to_numpy()
        w = np.zeros((reps, n)); np.add.at(w, (np.repeat(np.arange(reps), ix.shape[1]), ix.ravel()), 1)   # times each origin drawn
        wt = w[:, oi]                                                   # reps x points
        ev = g.event.to_numpy(bool); rs = g['phase_0.50'].eq('rising').to_numpy()
        out = {}
        for m in comps:
            a = g[m].to_numpy(float)
            out[m] = dict(sens=(wt[:, ev] @ a[ev]) / wt[:, ev].sum(1), fpr=(wt[:, ~ev] @ a[~ev]) / wt[:, ~ev].sum(1),
                          rising=(wt[:, ev & rs] @ a[ev & rs]) / wt[:, ev & rs].sum(1))
        per.append(out)
    return {m: {k: np.nanmean(np.vstack([p[m][k] for p in per]), 0) for k in ['sens', 'fpr', 'rising']} for m in comps}
M = ['Observed', 'Persistence', 'PP-Former', 'PatchTST']
ci = []
for block in [4, 8]:
    bt = boot_pooled(T, M, block, seed=4400 + block)
    pt = {m: T[T.model == m].groupby('fold').apply(rates, include_groups=False).mean() for m in M}
    for comp in ['Observed', 'Persistence']:
        for k, lab in [('sens', 'sensitivity'), ('fpr', 'FPR'), ('rising', 'rising-phase detection')]:
            kk = {'sens': 'sens', 'fpr': 'fpr', 'rising': 'rising_det'}[k]
            est = pt['PP-Former'][kk] - pt[comp][kk]; x = bt['PP-Former'][k] - bt[comp][k]
            ci.append(BL.summarize(f'{lab}: PP-Former - {comp}', est, x, np.ones(len(x), bool), dict(block_weeks=block, aggregation='fold-pooled')))
ci = pd.DataFrame(ci); ci.to_csv(OUT / 'classification_contrasts_foldpooled.csv', index=False)
# 4. onsets from the panel series
on_old = pd.read_csv(E5 / 'onset_events.csv')
recs = []
for (f, a), g in T[T.model == 'PP-Former'].groupby(['fold', 'age_group']):
    t0, t1 = g.date.min(), g.date.max()
    s = panel[(panel.age_group == a) & panel.date.between(t0, t1)].sort_values('date')
    thr = g.q75.iloc[0]; ev = (s.ili >= thr).to_numpy()
    if ev[0]: st, onset = 'left-censored (above q75 at window start)', None
    else:
        i = next((i for i in range(len(ev) - 1) if ev[i] and ev[i + 1]), None)
        st, onset = ('onset', s.date.iloc[i].date()) if i is not None else ('no sustained crossing', None)
    recs.append(dict(fold=f, age_group=a, status_panel=st, onset_panel=str(onset) if onset else None))
oc = pd.DataFrame(recs).merge(on_old[['fold', 'age_group', 'status', 'onset']], on=['fold', 'age_group'])
oc['agree'] = (oc.status_panel == oc.status) & ((oc.onset_panel == oc.onset) | oc.onset.isna())
oc.to_csv(OUT / 'check_onsets.csv', index=False)
summary = dict(multiplier_max_abs_diff=float(mx.abs_diff.max()), alarm_decisions_compared=len(cmp), alarm_mismatches=n_alarm_mismatch,
               exp5_table_max_abs_diff=table_diff, onset_rows=len(oc), onset_agree=int(oc.agree.sum()))
import json; (OUT / 'verification_summary.json').write_text(json.dumps(summary, indent=1)); print(summary)
pd.set_option('display.width', 220)
print(agg.round(3).to_string(index=False))
print(ci[ci.block_weeks == 4][['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(3).to_string(index=False))
print(cnt.groupby('model')[['TP', 'FP', 'FN', 'TN']].sum())
