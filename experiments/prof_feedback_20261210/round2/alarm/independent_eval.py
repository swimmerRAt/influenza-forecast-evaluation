"""Alarm rule (L4/Exp 5: event = ILI >= training q75; alarm = forecast >= m*q75, m set on the calibration season to FPR <= 0.15)
applied to evaluation data that played no part in designing the rule:
 (a) Korea 2026-27 (targets 2026-08-31..11-23): F5 weights locked 2026-11-24 before these data were collected; F5 q75 and
     F5 calibration-season multipliers; 6 models + Persistence + Observed (latest ILI >= q75).
 (b) Five external regions (TW, CH, UK, FR, PT; test seasons 2024, 2025): locked external ensembles (raw member mean),
     q75 from each region's training seasons, m from the 2023 calibration season.
Weekly classification (fold/season-pooled rates, mean over seasons/regions) and onset timing (first 2 consecutive weeks >= q75
vs first alarm at any horizon)."""
import sys, json; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, korea_preds as K
OUT = H / 'results'; W7 = pd.Timedelta(days=7)
MODELS = K.MODELS
def fit_m(pred, q75, event):
    r = np.sort((pred / q75)[~event])[::-1]; k = int(np.floor(.15 * len(r))); return float(np.clip(r[k], .2, 5))
def classify(t):
    return pd.Series(dict(n=len(t), events=int(t.event.sum()), sens=t[t.event].alarm.mean() if t.event.any() else np.nan,
                          fpr=t[~t.event].alarm.mean() if (~t.event).any() else np.nan, ppv=t[t.alarm].event.mean() if t.alarm.any() else np.nan))
def onsets(series, alarms, label):
    """series: DataFrame date, ili, q75 per group (whole season); alarms: rows with origin, alarm per model."""
    out = []
    for gk, s in series.groupby(label):
        gk = gk if isinstance(gk, tuple) else (gk,)
        sub = alarms
        for c, v in zip(label, gk): sub = sub[sub[c] == v]
        s = s.sort_values('date'); ev = (s.ili >= s.q75).to_numpy()
        win0 = sub.date.min()
        i = next((i for i in range(len(ev) - 1) if ev[i] and ev[i + 1]), None)
        rec = dict(zip(label, gk))
        if i is None: rec['status'] = 'no sustained crossing'; out.append(rec); continue
        onset = s.date.iloc[i]
        if onset < win0: rec.update(status='onset before first forecast target', onset=onset.date()); out.append(rec); continue
        rec.update(status='onset', onset=onset.date())
        a = sub[sub.alarm]
        for m, g in a.groupby('model'):
            rec[f'{m}_lead_weeks'] = (onset - g.origin.min()).days / 7
        out.append(rec)
    return pd.DataFrame(out)
# ---------------- (a) Korea 2026-27
q = pd.read_csv(P / 'matched_protocol_20261205/l4/decisions.csv')[['fold', 'age_group', 'q75']].drop_duplicates()
q5 = q[q.fold == 'F5'][['age_group', 'q75']]
SEL = K.SEL['reference']; mult = {}
for m in MODELS:
    mem = next(r['members'] for r in SEL if r['model'] == m and r['fold'] == 'F5')
    ds = pd.concat([pd.read_csv(K.SRC['reference'] / 'jobs' / j / 'predictions.csv') for j in mem]); ds = ds[ds.split == 'cal']
    e = ds.groupby(['age_group', 'horizon', 'date'], as_index=False).agg(y_true=('y_true', 'first'), y_pred=('y_pred', 'mean')).merge(q5, on='age_group')
    mult[m] = fit_m(e.y_pred.to_numpy(), e.q75.to_numpy(), (e.y_true >= e.q75).to_numpy())
e5 = pd.read_csv(R / 'exp5/results/multipliers.csv').query("fold == 'F5'").set_index('model').multiplier
mult['Persistence'] = float(e5['Persistence']); mult['Observed'] = 1.0
assert abs(mult['PP-Former'] - e5['PP-Former']) < 1e-6
ext = pd.read_csv(P / 'forecast_2026_27_20261209/data/kr_weekly_panel_ext.csv', parse_dates=['date'])
ili = ext.set_index(['age_group', 'date']).ili
kr = pd.read_csv(P / 'forecast_2026_27_20261209/results/korea_retro.csv', parse_dates=['origin', 'date'])
base = kr[kr.model == 'PP-Former'].copy(); base['y_pred'] = [ili[(a, o - W7)] for a, o in zip(base.age_group, base.origin)]
kr = pd.concat([kr, base.assign(model='Persistence'), base.assign(model='Observed')]).merge(q5, on='age_group')
kr['m'] = kr.model.map(mult); kr['alarm'] = kr.y_pred >= kr.m * kr.q75; kr['event'] = kr.y_true >= kr.q75
kr.to_csv(OUT / 'korea_2026_decisions.csv', index=False)
ka = kr.groupby('model').apply(classify, include_groups=False).assign(multiplier=pd.Series(mult))
ser = ext[(ext.date >= '2026-06-29')][['age_group', 'date', 'ili']].merge(q5, on='age_group')
ko = onsets(ser, kr, ['age_group'])
# ---------------- (b) external regions
EX = P / 'external_six_models_20261123'; esel = json.loads((EX / 'selection_locked.json').read_text())['selections']
rows = []; eon = []; emult = []
for code in ['TW', 'CH', 'UK', 'FR', 'PT']:
    man = json.loads((EX / f'inputs/{code}/manifest.json').read_text())
    pan = pd.read_csv(EX / f'inputs/{code}/kr_weekly_panel.csv', parse_dates=['date'])
    if 'primary_series' in pan: pan = pan[pan.primary_series.astype(bool)]
    cov = pan.date.between('2020-03-30', '2022-06-05')
    qq = pan[pan.season.isin(man['train_seasons']) & ~cov & pan.ili.notna()].groupby('age_group').ili.quantile(.75).rename('q75').reset_index()
    qq['age_group'] = qq.age_group.astype(str); pan['age_group'] = pan.age_group.astype(str)
    pil = pan.set_index(['age_group', 'date']).ili
    frames = []
    for m in MODELS:
        mem = next(r['members'] for r in esel if r['model'] == m and r['fold'] == code)
        ds = pd.concat([pd.read_csv(EX / 'jobs' / j / 'predictions.csv', parse_dates=['date', 'origin']) for j in mem])
        ds = ds[ds.split.isin(['cal', 'test'])]; ds['age_group'] = ds.age_group.astype(str)
        e = ds.groupby(['split', 'age_group', 'horizon', 'date', 'origin'], as_index=False).agg(y_true=('y_true', 'first'), y_pred=('y_pred', 'mean'))
        frames.append(e.assign(model=m))
    b0 = frames[0].copy(); b0['y_pred'] = [pil.get((a, o - W7), np.nan) for a, o in zip(b0.age_group, b0.origin)]
    b0['y_pred'] = b0.y_pred.fillna(0)
    frames += [b0.assign(model='Persistence'), b0.assign(model='Observed')]
    d = pd.concat(frames).merge(qq, on='age_group'); d['event'] = d.y_true >= d.q75
    d['season'] = np.where(d.split == 'cal', 2023, pan.set_index('date').season.groupby(level=0).first().reindex(d.date).to_numpy())
    for m, g in d[d.split == 'cal'].groupby('model'):
        mm = 1.0 if m == 'Observed' else fit_m(g.y_pred.to_numpy(), g.q75.to_numpy(), g.event.to_numpy())
        d.loc[d.model == m, 'm'] = mm; emult.append(dict(region=code, model=m, multiplier=mm))
    d['alarm'] = d.y_pred >= d.m * d.q75; t = d[d.split == 'test'].assign(region=code); rows.append(t)
    for s in [2024, 2025]:
        ss = pan[(pan.season == s)][['age_group', 'date', 'ili']].merge(qq, on='age_group')
        o = onsets(ss, t[t.season == s], ['age_group']); eon.append(o.assign(region=code, season=s))
T = pd.concat(rows); T.to_csv(OUT / 'external_decisions.csv.gz', index=False)
per = T.groupby(['model', 'region', 'season']).apply(classify, include_groups=False).reset_index()
ea = per.groupby('model')[['sens', 'fpr', 'ppv']].mean()
per.to_csv(OUT / 'external_classification_by_region_season.csv', index=False); pd.DataFrame(emult).to_csv(OUT / 'external_multipliers.csv', index=False)
EO = pd.concat(eon, ignore_index=True); EO.to_csv(OUT / 'external_onsets.csv', index=False)
ka.to_csv(OUT / 'korea_2026_classification.csv'); ko.to_csv(OUT / 'korea_2026_onsets.csv', index=False)
def onset_summary(O):
    ev = O[O.status == 'onset']; s = []
    for m in MODELS + ['Persistence', 'Observed']:
        c = f'{m}_lead_weeks'; L = ev[c] if c in ev else pd.Series(np.nan, index=ev.index)
        s.append(dict(model=m, events=len(ev), median_lead=L.median(), share_lead_ge1=(L >= 1).mean(), share_premature_gt4=(L > 4).mean(),
                      share_late=(L < 0).mean(), share_no_alert=L.isna().mean()))
    return pd.DataFrame(s)
ks = onset_summary(ko); es = onset_summary(EO); ks.to_csv(OUT / 'korea_2026_onset_summary.csv', index=False); es.to_csv(OUT / 'external_onset_summary.csv', index=False)
pd.set_option('display.width', 220)
print('Korea 2026-27'); print(ka.round(3)); print(ko.to_string(index=False)); print(ks.round(2).to_string(index=False))
print('External (mean over region-seasons)'); print(ea.round(3)); print(EO.status.value_counts()); print(es.round(2).to_string(index=False))
