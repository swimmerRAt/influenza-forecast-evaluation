"""Item 1: KST timing of forecast reference time vs. weather inputs, for example origins (4 test seasons + 2026-27 F5)."""
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parent
D = pd.Timedelta
keys = pd.read_csv(P / 'korea_six_models_20261123/summary/fixed_test_keys.csv', parse_dates=['date'])
orig = (keys.date - pd.to_timedelta(keys.horizon * 7, 'D'))
ex = {}
for f, g in keys.assign(origin=orig).groupby('fold'):
    ex[f'{f} first origin'] = g.origin.min(); ex[f'{f} last origin'] = g.origin.max()
for s in ['2026-08-24', '2026-08-31', '2026-09-07']:
    ex[f'2026-27 F5 origin'] = None
ex = {k: v for k, v in ex.items() if v is not None}
ex.update({'2026-27 (F5) origin 2026-08-24': pd.Timestamp('2026-08-24'), '2026-27 (F5) origin 2026-08-31': pd.Timestamp('2026-08-31'),
           '2026-27 (F5) origin 2026-09-07': pd.Timestamp('2026-09-07')})
fmt = lambda t: t.strftime('%Y-%m-%d(%a) %H:%M')
rows = []
for k, t in ex.items():
    ref = t + D(days=3, hours=18)                 # KDCA Thu update of ILI week t-1 (Sun t-8 .. Sat t-2): reference time
    rows.append(dict(case=k, origin_week_label=t.date(),
                     reference_time_KST=fmt(ref),
                     paper_weather_last_obs=fmt(t + D(days=6, hours=23, minutes=59)),
                     paper_weather_available=fmt(t + D(days=7, hours=10)),
                     paper_after_reference_h=round(((t + D(days=7, hours=10)) - ref) / D(hours=1), 1),
                     h1_target_ILI_week=f'{(t + D(days=6)).date()}..{(t + D(days=12)).date()}',
                     fixed_weather_last_obs=fmt(t - D(days=1) + D(hours=23, minutes=59)),
                     fixed_weather_available=fmt(t + D(hours=10)),
                     fixed_margin_h=round((ref - (t + D(hours=10))) / D(hours=1), 1)))
r = pd.DataFrame(rows); (H / 'results').mkdir(exist_ok=True); r.to_csv(H / 'results/timing_kst.csv', index=False)
print(r.to_string(index=False))
