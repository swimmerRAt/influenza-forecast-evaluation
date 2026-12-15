"""Influenza virus detection rate as first published in the KDCA weekly sentinel bulletin (44 issues, 2024-W24..2025-W15,
text extracted by kdca_replay_20261120) vs the FluNet-derived detection_rate used as model input (paper panel).
Question: is the detection rate published in the same issue as ILI (so it shares ILI's real-time delay), and do the
FluNet values equal what KDCA published?"""
import re, json; from pathlib import Path
import pandas as pd
P = Path(__file__).resolve().parents[3]; KR = P / 'kdca_replay_20261120'
man = {f"{r['year']}w{r['week']:02d}": r for r in json.loads((KR / 'release_manifest.json').read_text())}
lags = pd.read_csv(KR / 'results/publication_lags.csv').set_index('issue')
rows = []
for f in sorted((KR / 'raw').glob('*.txt')):
    t = f.read_text(); stem = f.stem
    sec = t[t.index('주별 인플루엔자바이러스 검출 현황'):]
    m = re.search(r'인플루엔자\s*바이러스\s*([\d.]+)%\s*검출', sec)
    prev = re.search(r'\((\d{4})-(\d{4})절기\s*(\d+)주\s*검출률\s*([\d.]+)%\)', sec)
    # table: rows "<n>주" followed by total detection rate; keep the weeks listed in this issue (revisions of earlier weeks)
    tab = re.findall(r'\n(\d+)주\n([\d.]+)\n', sec[:3000])
    rows.append(dict(issue=stem, year=int(stem[:4]), week=int(stem[5:]), posted_date=man[stem]['posted_date'],
                     ili_week_end=lags.loc[stem, 'last_observation_end'], headline_rate=float(m.group(1)) if m else None,
                     table_weeks='|'.join(f'{w}:{v}' for w, v in tab),
                     last_season_same_week=float(prev.group(4)) if prev else None))
d = pd.DataFrame(rows)
panel = pd.read_csv(P / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv', parse_dates=['date'])
fl = panel[panel.age_group == panel.age_group.iloc[0]][['iso_year', 'iso_week', 'date', 'detection_rate']]
d = d.merge(fl.rename(columns={'iso_year': 'year', 'iso_week': 'week'}), on=['year', 'week'], how='left')
# extended panel (2026-27 work) covers weeks after the paper panel end
ext = P / 'forecast_2026_27_20261209/data'
d['diff_pct_points'] = d.headline_rate - d.detection_rate
d.to_csv(Path(__file__).parent / 'kdca_vs_flunet.csv', index=False)
pd.set_option('display.width', 220)
print(d[['issue', 'posted_date', 'ili_week_end', 'headline_rate', 'detection_rate', 'diff_pct_points']].to_string(index=False))
print('issues with headline parsed:', d.headline_rate.notna().sum(), '/', len(d), ' |diff|<=0.05:', (d.diff_pct_points.abs() <= 0.05).sum(),
      ' max|diff|:', d.diff_pct_points.abs().max())
