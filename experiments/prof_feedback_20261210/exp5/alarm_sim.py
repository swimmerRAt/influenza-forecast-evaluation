"""Exp 5 (feedback 12, exploratory): epidemic-alert simulation on the paper's Korean test forecasts (F2-F5).
Event: target-week ILI >= fold/age training q75 (same as L4). Alert rules
  A Observed      : latest available ILI (week t-1 under the paper's 1-week delay) >= q75 (no calibration; current practice)
  B Persistence   : persistence forecast >= m*q75
  C PP-Former (and PatchTST for reference): forecast >= m*q75
m: L4 rule - one multiplier per fold, bisection on [0.2, 5] (40 steps) to FPR<=0.15 on the fold's calibration season.
Outputs: (1) weekly classification by horizon - sensitivity, FPR, miss rate in rising-phase event weeks, with paired MBB CIs;
(2) onset timing per season x age - first sustained crossing (2 consecutive weeks >= q75) vs first alert issued
(any horizon 1-4), lead time in weeks, premature (>4 wk early) and missed onsets."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import numpy as np, pandas as pd, bootlib as BL
P = H.parents[1]; OUT = H / 'results'; W = pd.Timedelta(weeks=1)
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
b = pd.read_csv(P / 'matched_protocol_20261205/baseline_predictions.csv', parse_dates=['date', 'origin'])
b = b[b.split.isin(['cal', 'test'])]
q = pd.read_csv(P / 'matched_protocol_20261205/l4/decisions.csv')[['fold', 'age_group', 'q75']].drop_duplicates()
assert not q.duplicated(['fold', 'age_group']).any()
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date']).set_index(['age_group', 'date']).ili
base = b[b.model == 'PP-Former'][KEY + ['origin', 'y_true', 'sd']].copy()
base['latest'] = [panel[(a, o - W)] for a, o in zip(base.age_group, base.origin)]
frames = [b[b.model.isin(['PP-Former', 'PatchTST'])][KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']],
          base.assign(y_pred=base.latest, model='Persistence')[KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']],
          base.assign(y_pred=base.latest, model='Observed')[KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']]]
d = pd.concat(frames, ignore_index=True).merge(q, on=['fold', 'age_group'], validate='many_to_one')
d['event'] = d.y_true >= d.q75
def fpr(g, m): a = g.y_pred >= m * g.q75; return ((~g.event) & a).sum() / (~g.event).sum()
def fit(g):
    lo, hi = .2, 5.
    for _ in range(40):
        mid = (lo + hi) / 2
        if fpr(g, mid) > .15: lo = mid
        else: hi = mid
    return (lo + hi) / 2
mult = []
for (f, m), g in d[d.split == 'cal'].groupby(['fold', 'model']):
    mult.append(dict(fold=f, model=m, multiplier=1.0 if m == 'Observed' else fit(g)))
mult = pd.DataFrame(mult); mult.to_csv(OUT / 'multipliers.csv', index=False)
ref = pd.read_csv(P / 'matched_protocol_20261205/l4/calibration_audit.csv').query("mode == 'local'")
chk = mult[mult.model == 'PP-Former'].merge(ref, on='fold'); assert np.allclose(chk.multiplier_x, chk.multiplier_y), chk
t = d[d.split == 'test'].merge(mult, on=['fold', 'model'])
t['alarm'] = t.y_pred >= t.multiplier * t.q75
ctx = pd.read_csv(P / 'matched_protocol_20261205/summary/phase_context.csv', parse_dates=['date'])[KEY + ['phase_0.50']]
t = t.merge(ctx, on=KEY, validate='many_to_one'); t['season'] = t.fold
t['hit'] = (t.alarm & t.event).astype(float); t['false_alarm'] = (t.alarm & ~t.event).astype(float)
t.to_csv(OUT / 'test_decisions.csv', index=False)
M = ['Observed', 'Persistence', 'PP-Former', 'PatchTST']
# ---- (1) weekly classification, mean over folds of per-fold rates (L4 convention), by horizon and overall
rows = []
for m in M:
    for h in ['all', 1, 2, 3, 4]:
        g = t[t.model == m] if h == 'all' else t[(t.model == m) & (t.horizon == h)]
        per = g.groupby('fold').apply(lambda x: pd.Series(dict(
            sens=x[x.event].alarm.mean(), fpr=x[~x.event].alarm.mean(),
            miss_rising=1 - x[x.event & x['phase_0.50'].eq('rising')].alarm.mean(),
            alarms=x.alarm.sum(), ppv=x[x.alarm].event.mean() if x.alarm.any() else np.nan)), include_groups=False)
        rows.append(dict(model=m, horizon=h, sensitivity=per.sens.mean(), fpr=per.fpr.mean(), miss_rate_rising=per.miss_rising.mean(),
                         ppv=per.ppv.mean(), fpr_min=per.fpr.min(), fpr_max=per.fpr.max()))
cls = pd.DataFrame(rows); cls.to_csv(OUT / 'classification.csv', index=False)
# paired MBB CIs (macro over age x horizon cells within season, seasons equal) for PP-Former minus comparators
wide = t.pivot_table(index=KEY + ['origin', 'season', 'event', 'phase_0.50'], columns='model', values='alarm').reset_index()
ci = []
for comp in ['Observed', 'Persistence']:
    wide[f'd_{comp}'] = wide['PP-Former'].astype(float) - wide[comp].astype(float)
for block in [4, 8]:
    ser = {}
    for comp in ['Observed', 'Persistence']:
        ser[f'sensitivity: PP-Former - {comp}'] = (f'd_{comp}', wide.event)
        ser[f'FPR: PP-Former - {comp}'] = (f'd_{comp}', ~wide.event)
        ser[f'rising-phase detection: PP-Former - {comp}'] = (f'd_{comp}', wide.event & wide['phase_0.50'].eq('rising'))
    dr = BL.boot(wide, ser, block, seed=20261210 + block)
    for k, (c, mk) in ser.items():
        ci.append(BL.summarize(k, BL.macro(wide[mk], c), *dr[k], dict(block_weeks=block, note='cell-macro (age x horizon), seasons equal')))
pd.DataFrame(ci).to_csv(OUT / 'classification_contrasts.csv', index=False)
# ---- (2) onset timing
on = []
tt = t[t.split == 'test']
for (f, a), g in tt[tt.model == 'PP-Former'].groupby(['fold', 'age_group']):
    s = g[g.horizon == 1].sort_values('date')[['date', 'y_true', 'q75']].drop_duplicates('date')
    ev = (s.y_true >= s.q75).to_numpy(); dates = s.date.to_numpy()
    if ev[0]: on.append(dict(fold=f, age_group=a, status='left-censored (above q75 at window start)')); continue
    idx = next((i for i in range(len(ev) - 1) if ev[i] and ev[i + 1]), None)
    if idx is None: on.append(dict(fold=f, age_group=a, status='no sustained crossing')); continue
    onset = pd.Timestamp(dates[idx]); first_origin = tt[(tt.fold == f) & (tt.age_group == a)].origin.min()
    rec = dict(fold=f, age_group=a, status='onset', onset=onset.date(), first_origin=first_origin.date())
    for m in M:
        al = tt[(tt.model == m) & (tt.fold == f) & (tt.age_group == a) & tt.alarm]
        # first alert issued at an origin whose forecast window (t+1..t+4) reaches the onset period or earlier
        o = al.origin.min()
        rec[f'{m}_first_alert_origin'] = o.date() if pd.notna(o) else None
        rec[f'{m}_lead_weeks'] = (onset - o).days / 7 if pd.notna(o) else np.nan
    on.append(rec)
on = pd.DataFrame(on); on.to_csv(OUT / 'onset_events.csv', index=False)
ev = on[on.status == 'onset']; summ = []
for m in M:
    L = ev[f'{m}_lead_weeks']
    summ.append(dict(model=m, events=len(ev), median_lead=L.median(), mean_lead=L.mean(), share_lead_ge1=(L >= 1).mean(),
                     share_premature_gt4=(L > 4).mean(), share_late=(L < 0).mean(), share_no_alert=L.isna().mean(),
                     mean_delay_when_late=(-L[L < 0]).mean()))
summ = pd.DataFrame(summ); summ.to_csv(OUT / 'onset_summary.csv', index=False)
pd.set_option('display.width', 220)
print(mult.pivot(index='model', columns='fold', values='multiplier').round(3))
print(cls[cls.horizon == 'all'].round(3).to_string(index=False)); print(cls.pivot(index='model', columns='horizon', values='sensitivity').round(3))
print(pd.DataFrame(ci).query('block_weeks == 4')[['contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(3).to_string(index=False))
print(on.status.value_counts()); print(summ.round(2).to_string(index=False))
