"""Feedback 8: is the 10% laboratory-onset rule applied to unrounded positivity? Re-derive lab onset per season
with the exact rule of emerging_timing_20261207/tools/step2_korea_timing.py using (a) unrounded positivity (as coded)
and (b) positivity rounded to 1 decimal before comparison; report seasons whose onset would change and the trend."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
E_ = Path(__file__).resolve().parents[2] / 'emerging_timing_20261207'
fn = pd.read_csv(E_ / 'data/flunet_positivity.csv', parse_dates=['date'])
k = fn[fn.COUNTRY_CODE == 'KOR'].sort_values('date').copy()
k['season'] = [d.year if d.month >= 7 else d.year - 1 for d in k.date]
ref = pd.read_csv(E_ / 'results/step2_korea_season_timing.csv')
def first(dates, m, n=2):
    m = m.to_numpy()
    for i in range(len(m) - n + 1):
        if m[i:i + n].all(): return dates.iloc[i]
    return pd.NaT
rows = []
for s, g in k.groupby('season'):
    if s < 2005: continue
    ok = g.head(26).positivity.notna().sum() >= 20
    a = first(g.date, g.positivity >= 10) if ok else pd.NaT
    b = first(g.date, g.positivity.round(1) >= 10) if ok else pd.NaT
    near = g[(g.positivity >= 9.95) & (g.positivity < 10)]
    rows.append(dict(start_year=s, onset_unrounded=a, onset_rounded_1dp=b, changed=(a != b) and not (pd.isna(a) and pd.isna(b)),
                     weeks_in_9_95_to_10=', '.join(f'{d.date()} ({p:.5f}%, {int(x)}/{int(n)})' for d, p, x, n in zip(near.date, near.positivity, near.INF_ALL, near.SPEC_PROCESSED_NB))))
r = pd.DataFrame(rows)
m = r.merge(ref[['start_year', 'lab_onset']], on='start_year', how='left')
m['matches_paper_code'] = pd.to_datetime(m.lab_onset).eq(m.onset_unrounded) | (m.lab_onset.isna() & m.onset_unrounded.isna())
m.to_csv(Path(__file__).with_name('lab_onset_rounding.csv'), index=False)
print(m.to_string(index=False))
def wk(d): return (d - pd.Timestamp(year=d.year if d.month >= 7 else d.year - 1, month=9, day=1)).days / 7
use = m[~m.start_year.isin([2009, 2020, 2021])].dropna(subset=['onset_unrounded'])
for col in ['onset_unrounded', 'onset_rounded_1dp']:
    y = use[col].map(wk); res = stats.theilslopes(y, use.start_year)
    print(col, 'Theil-Sen', round(res[0], 3), 'CI', round(res[2], 3), round(res[3], 3))
