"""Build one weekly panel for the timing analysis (step 1).

Outputs (data/):
  korea_ili_allage.csv  KDCA national all-age ILI per 1,000 outpatient visits, seasons 2005-06 to 2026-27
  taiwan_ili_allage.csv Taiwan CDC NHI outpatient ILI %, all ages (sum of ILI visits / sum of all visits)
  flunet_positivity.csv WHO FluNet influenza positivity (INF_ALL / SPEC_PROCESSED_NB) for KOR, CHN, HKG, JPN, THA, PHL
"""
import json, re
from pathlib import Path
import datetime as dt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / 'raw', ROOT / 'data'
OUT.mkdir(exist_ok=True)


def kdca_week_monday(year, week):
    """KDCA weeks run Sunday-Saturday; label by the Monday (same rule as the main study panel)."""
    first = dt.date(year, 1, 1)
    sunday = first - dt.timedelta(days=(first.weekday() + 1) % 7)
    return pd.Timestamp(sunday + dt.timedelta(days=7 * (week - 1) + 1))


# ---- Korea (KDCA all-age)
payload = json.loads((RAW / 'ili_allage_2005_2026.json').read_text())['value']
rows = []
for rec in payload['data']:
    season = int(re.fullmatch(r'전체\((\d{4})-(\d{4})절기\)', rec['TITLE'])[1])
    for i, h in enumerate(payload['headerList'], 1):
        week = int(h['TITLE'].removesuffix('주'))
        val = rec.get(f'COLUMN{i}', '')
        if val in ('', '집계 중'):
            continue
        year = season if week >= 36 else season + 1
        rows.append(dict(season=season, kdca_year=year, kdca_week=week,
                         date=kdca_week_monday(year, week), ili=float(val)))
kr = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
assert kr.date.is_unique
# consistency with the panel used in the main study (2017-09-04 onward)
ref = pd.read_csv(ROOT.parent / 'korea_allage_20261203/inputs/kdca_official_all_age.csv', parse_dates=['date'])
chk = ref.merge(kr, on='date', suffixes=('_ref', ''))
assert len(chk) == len(ref) and np.allclose(chk.ili_ref, chk.ili), 'KDCA all-age values differ from main-study snapshot'
kr.to_csv(OUT / 'korea_ili_allage.csv', index=False)

# ---- Taiwan (NIDSS, all-age = summed visits)
charts = json.loads((RAW / 'taiwan_nidss/age_history_charts.json').read_text())
pct = next(c for c in charts if '百分比' in c['title_text'])
cnt = next(c for c in charts if '人次' in c['title_text'])
assert pct['xAxis_categories'] == cnt['xAxis_categories']
P = pd.DataFrame({s['name']: s['data'] for s in pct['series']}, index=pct['xAxis_categories']).astype(float)
C = pd.DataFrame({s['name']: s['data'] for s in cnt['series']}, index=cnt['xAxis_categories']).astype(float)
denom = C / (P / 100.0)
tw = pd.DataFrame({'yearweek': P.index, 'ili_visits': C.sum(axis=1, min_count=8).values,
                   'all_visits': denom.sum(axis=1, min_count=8).values})
tw['ili_pct'] = 100 * tw.ili_visits / tw.all_visits
tw['iso_year'] = tw.yearweek.str[:4].astype(int)
tw['iso_week'] = tw.yearweek.str[4:].astype(int)
tw = tw[tw.ili_visits.gt(0) & tw.all_visits.notna()].copy()
tw['date'] = [pd.Timestamp(dt.date.fromisocalendar(y, w, 1)) if w <= dt.date(y, 12, 28).isocalendar()[1] else pd.NaT
              for y, w in zip(tw.iso_year, tw.iso_week)]
tw = tw.dropna(subset=['date'])
tw.to_csv(OUT / 'taiwan_ili_allage.csv', index=False)

# ---- FluNet positivity
fn = pd.read_csv(RAW / 'flunet_full.csv', low_memory=False,
                 usecols=['COUNTRY_CODE', 'ISO_WEEKSTARTDATE', 'ISO_YEAR', 'ISO_WEEK', 'ORIGIN_SOURCE',
                          'SPEC_PROCESSED_NB', 'INF_ALL', 'INF_A', 'INF_B', 'AH3', 'AH1N12009'])
fn = fn[fn.COUNTRY_CODE.isin(['KOR', 'CHN', 'HKG', 'JPN', 'THA', 'PHL'])]
agg = (fn.groupby(['COUNTRY_CODE', 'ISO_WEEKSTARTDATE', 'ISO_YEAR', 'ISO_WEEK'], as_index=False)
         [['SPEC_PROCESSED_NB', 'INF_ALL', 'INF_A', 'INF_B', 'AH3', 'AH1N12009']].sum(min_count=1))
agg['date'] = pd.to_datetime(agg.ISO_WEEKSTARTDATE)
agg['positivity'] = np.where(agg.SPEC_PROCESSED_NB >= 10, 100 * agg.INF_ALL / agg.SPEC_PROCESSED_NB, np.nan)
agg.to_csv(OUT / 'flunet_positivity.csv', index=False)

# ---- coverage report
lines = ['# Data coverage (step 1)', '',
         f'- Korea KDCA all-age ILI: {kr.date.min().date()} to {kr.date.max().date()}, {len(kr)} weeks, '
         f'seasons {kr.season.min()}-{kr.season.max()}; matches main-study snapshot on {len(chk)} overlapping weeks',
         f'- Taiwan NIDSS all-age ILI %: {tw.date.min().date()} to {tw.date.max().date()}, {len(tw)} weeks', '',
         '| FluNet country | first week | last week | weeks with ≥10 specimens |', '|---|---|---|---:|']
for c, g in agg.groupby('COUNTRY_CODE'):
    ok = g[g.positivity.notna()]
    lines.append(f'| {c} | {ok.date.min().date()} | {ok.date.max().date()} | {len(ok)} |')
(ROOT / 'DATA_COVERAGE.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
