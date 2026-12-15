"""WHO FluNet real-time availability for Korea from archived snapshots of the FluNet CSV (VIW_FNT, Internet Archive).
For each snapshot: latest ISO week present for KOR, delay from that week's end (Sunday) to the capture time, and
agreement of every week's value with the detection_rate used by the model (paper panel / extended 2026-27 panel)."""
import sys, json; from pathlib import Path
import pandas as pd, numpy as np
H = Path(__file__).resolve().parent; P = H.parents[2]; RAW = H / 'wayback_raw'
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date'])
pan = panel[panel.age_group == panel.age_group.iloc[0]][['date', 'detection_rate']].rename(columns={'detection_rate': 'panel_rate'})
rows = []; detail = []
for f in sorted(RAW.glob('fnt_*.csv')):
    cap = pd.Timestamp(f.stem[4:8] + '-' + f.stem[8:10] + '-' + f.stem[10:12])
    stamp = {'20240729': '2024-07-29 01:59', '20251125': '2025-11-25 15:39', '20260618': '2026-06-18 03:54', '20260922': '2026-09-22 06:59'}[f.stem[4:]]
    d = pd.read_csv(f, low_memory=False, parse_dates=['ISO_WEEKSTARTDATE'])
    for cc in ['KOR', 'GBR', 'FRA', 'CHE', 'PRT', 'JPN', 'USA']:
        k = d[d.COUNTRY_CODE == cc]
        if k.empty: continue
        k = k[pd.to_numeric(k.SPEC_PROCESSED_NB, errors='coerce').fillna(0) > 0]
        if k.empty: continue
        last = k.ISO_WEEKSTARTDATE.max(); week_end = last + pd.Timedelta(days=6)
        rows.append(dict(snapshot_utc=stamp, country=cc, sources='|'.join(sorted(k.ORIGIN_SOURCE.dropna().unique())),
                         latest_iso_week=f'{int(k[k.ISO_WEEKSTARTDATE == last].ISO_YEAR.iloc[0])}-W{int(k[k.ISO_WEEKSTARTDATE == last].ISO_WEEK.iloc[0]):02d}',
                         latest_week_start=last.date(), days_after_week_end=(pd.Timestamp(stamp) - week_end).total_seconds() / 86400,
                         weeks_behind_capture_week=int(((pd.Timestamp(stamp).normalize() - pd.to_timedelta(pd.Timestamp(stamp).weekday(), 'D')) - last).days // 7)))
    k = d[(d.COUNTRY_CODE == 'KOR')]
    k = k.assign(INF_ALL=pd.to_numeric(k.INF_ALL, errors='coerce'), SPEC_PROCESSED_NB=pd.to_numeric(k.SPEC_PROCESSED_NB, errors='coerce'))
    g = k.groupby('ISO_WEEKSTARTDATE')[['INF_ALL', 'SPEC_PROCESSED_NB']].sum(min_count=1).reset_index()
    g['snap_rate'] = 100 * g.INF_ALL / g.SPEC_PROCESSED_NB
    m = g.rename(columns={'ISO_WEEKSTARTDATE': 'date'}).merge(pan, on='date')
    m['snapshot_utc'] = stamp; detail.append(m)
R = pd.DataFrame(rows); D = pd.concat(detail)
D['abs_diff'] = (D.snap_rate - D.panel_rate).abs()
R.to_csv(H / 'flunet_snapshot_latency.csv', index=False); D.to_csv(H / 'flunet_snapshot_vs_panel.csv', index=False)
pd.set_option('display.width', 220)
print(R.to_string(index=False))
print(D.groupby('snapshot_utc').agg(weeks=('date', 'size'), first=('date', 'min'), last=('date', 'max'),
      max_abs_diff=('abs_diff', 'max'), n_diff_gt_0p1=('abs_diff', lambda v: int((v > 0.1).sum()))).to_string())
