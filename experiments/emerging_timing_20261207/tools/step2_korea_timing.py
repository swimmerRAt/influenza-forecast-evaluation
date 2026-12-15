"""Step 2: has influenza season onset in South Korea moved earlier? (descriptive, 2005-06 to 2026-27)

Season window: ISO-like week 27 (early July) to week 26 of the next year, labelled by start year.
Onset definitions (both reported):
  ILI onset   first week from early July with KDCA all-age ILI >= threshold for 2 consecutive weeks;
              threshold = mean + 2 SD of weeks 21-35 ILI in the previous 3 non-pandemic-disrupted seasons
              (KDCA-style baseline; reproduced here, not the official published value)
  Lab onset   first week from early July with FluNet KOR positivity >= 10% for 2 consecutive weeks
Peak: week of maximum ILI in the window. Dominant subtype: share of A(H1N1)pdm09 / A(H3N2) / B among
positives during the 8 weeks from lab onset.
Seasons 2020-21 and 2021-22 (COVID-19 disruption) are reported but excluded from trend statistics;
2009-10 (pandemic) is flagged and excluded from trend statistics.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D, R, F = ROOT / 'data', ROOT / 'results', ROOT / 'figures'
R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)

kr = pd.read_csv(D / 'korea_ili_allage.csv', parse_dates=['date'])
fn = pd.read_csv(D / 'flunet_positivity.csv', parse_dates=['date'])
kor = fn[fn.COUNTRY_CODE == 'KOR'].sort_values('date')
temp = pd.read_csv(D / 'seoul_asos108_aug_nov.csv', parse_dates=['date'])
temp['mean'] = (temp.min_temp + temp.max_temp) / 2


def season_of(d):
    # season starts on the Monday of the week containing July 1 (approx. week 27)
    return d.year if d.month >= 7 else d.year - 1


kr['season'] = kr.date.map(season_of)
kor = kor.assign(season=kor.date.map(season_of))
DISRUPTED = {2020, 2021}
PANDEMIC = {2009}


def first_sustained(dates, mask, k=2):
    m = mask.to_numpy()
    for i in range(len(m) - k + 1):
        if m[i:i + k].all():
            return dates.iloc[i]
    return pd.NaT


rows = []
seasons = sorted(s for s in kr.season.unique() if s >= 2005)
for s in seasons:
    g = kr[kr.season == s].sort_values('date')
    prev = [p for p in range(s - 1, 2000, -1) if p not in DISRUPTED | PANDEMIC][:3]
    # baseline: weeks 21-35 (late May-August) of calendar year p+1 for each of the previous 3 seasons p
    base = kr[kr.date.dt.year.isin([p + 1 for p in prev]) & kr.kdca_week.between(21, 35)].ili
    thr = base.mean() + 2 * base.std() if len(base) >= 10 else np.nan
    ili_onset = first_sustained(g.date, g.ili >= thr) if np.isfinite(thr) else pd.NaT
    peak = g.loc[g.ili.idxmax()]
    k = kor[kor.season == s].sort_values('date')
    # lab onset only when FluNet covers the onset period: >=20 of the first 26 weeks (Jul-Dec) with >=10 specimens
    lab_ok = k.head(26).positivity.notna().sum() >= 20
    lab_onset = first_sustained(k.date, k.positivity >= 10) if lab_ok else pd.NaT
    sub = dict(h1=np.nan, h3=np.nan, b=np.nan)
    if pd.notna(lab_onset):
        w = k[(k.date >= lab_onset) & (k.date < lab_onset + pd.Timedelta(weeks=8))]
        tot = w[['AH1N12009', 'AH3', 'INF_B']].sum()
        if tot.sum() > 0:
            sub = dict(h1=tot.AH1N12009 / tot.sum(), h3=tot.AH3 / tot.sum(), b=tot.INF_B / tot.sum())
    t = temp[(temp.date.dt.year == s) & (temp.date.dt.month == 9)]['mean'].mean()
    t_aug = temp[(temp.date.dt.year == s) & (temp.date.dt.month == 8)]['mean'].mean()
    sept1 = pd.Timestamp(f'{s}-09-01')
    wk = lambda d: (d - sept1).days / 7 if pd.notna(d) else np.nan
    dom = max(sub, key=lambda x: -1 if np.isnan(sub[x]) else sub[x]) if not all(np.isnan(v) for v in sub.values()) else ''
    rows.append(dict(season=f'{s}-{str(s + 1)[2:]}', start_year=s, threshold=round(thr, 2),
                     ili_onset=ili_onset.date() if pd.notna(ili_onset) else None,
                     ili_onset_weeks_after_sep1=wk(ili_onset),
                     lab_onset=lab_onset.date() if pd.notna(lab_onset) else None,
                     lab_onset_weeks_after_sep1=wk(lab_onset),
                     peak_date=peak.date.date(), peak_weeks_after_sep1=wk(peak.date), peak_ili=peak.ili,
                     dominant_at_onset={'h1': 'A(H1N1)pdm09', 'h3': 'A(H3N2)', 'b': 'B'}.get(dom, ''),
                     share_h1=sub['h1'], share_h3=sub['h3'], share_b=sub['b'],
                     seoul_aug_mean_temp=t_aug, seoul_sep_mean_temp=t,
                     flag='pandemic' if s in PANDEMIC else ('COVID-19 disruption' if s in DISRUPTED else
                          ('in progress' if s == max(seasons) else ''))))
tab = pd.DataFrame(rows)
tab.to_csv(R / 'step2_korea_season_timing.csv', index=False)

# ---- trend statistics (exclude pandemic, disrupted, and in-progress season for the trend; report it separately)
use = tab[~tab.start_year.isin(PANDEMIC | DISRUPTED)]
lines = ['# Step 2. Timing of influenza seasons, South Korea, 2005-06 to 2026-27', '',
         'Weeks are counted from September 1 of the season start year (negative = before September 1).', '',
         '| Season | ILI threshold | ILI onset | Lab onset (positivity ≥10%) | Peak | Peak ILI | Dominant at onset | Seoul Sep mean °C | Note |',
         '|---|---:|---|---|---|---:|---|---:|---|']
for r in tab.itertuples():
    f = lambda d, w: f'{d} ({w:+.0f} wk)' if d is not None and pd.notna(w) else 'none'
    lines.append(f'| {r.season} | {r.threshold} | {f(r.ili_onset, r.ili_onset_weeks_after_sep1)} | '
                 f'{f(r.lab_onset, r.lab_onset_weeks_after_sep1)} | {r.peak_date} ({r.peak_weeks_after_sep1:+.0f} wk) | '
                 f'{r.peak_ili:.1f} | {r.dominant_at_onset} | {r.seoul_sep_mean_temp:.1f} | {r.flag} |')
lines += ['', '## Trend (excluding 2009-10, 2020-21, 2021-22)', '']
for col, name in [('ili_onset_weeks_after_sep1', 'ILI onset'), ('lab_onset_weeks_after_sep1', 'Lab onset'),
                  ('peak_weeks_after_sep1', 'Peak')]:
    for label, sub in [('all seasons incl. 2026-27', use), ('completed seasons only', use[use.flag != 'in progress'])]:
        x = sub[['start_year', col]].dropna()
        if len(x) < 5:
            continue
        rho, p = stats.spearmanr(x.start_year, x[col])
        ts = stats.theilslopes(x[col], x.start_year)
        lines.append(f'- {name}, {label}: n={len(x)}, Theil-Sen slope {ts.slope:+.2f} wk/yr '
                     f'(95% CI {ts.low_slope:+.2f} to {ts.high_slope:+.2f}); Spearman rho {rho:+.2f}, p={p:.3f}')
    pre = use[(use.start_year <= 2019)][col].dropna(); post = use[(use.start_year >= 2022)][col].dropna()
    if len(pre) and len(post):
        lines.append(f'  - mean {name}: 2005-2019 {pre.mean():+.1f} wk (n={len(pre)}) vs 2022-2026 '
                     f'{post.mean():+.1f} wk (n={len(post)}); Mann-Whitney p={stats.mannwhitneyu(pre, post).pvalue:.3f}')
x = use[['seoul_sep_mean_temp', 'lab_onset_weeks_after_sep1']].dropna()
rho, p = stats.spearmanr(x.seoul_sep_mean_temp, x.lab_onset_weeks_after_sep1)
ts = stats.theilslopes(use.seoul_sep_mean_temp.dropna(), use.dropna(subset=['seoul_sep_mean_temp']).start_year)
lines += ['', '## Temperature (descriptive only; ecological, few seasons — not causal)', '',
          f'- Seoul September mean temperature trend: {ts.slope:+.3f} °C/yr (95% CI {ts.low_slope:+.3f} to {ts.high_slope:+.3f})',
          f'- Spearman rho between September mean temperature and lab onset week: {rho:+.2f}, p={p:.3f}, n={len(x)}']
(R / 'STEP2_KO_RESULTS.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))

# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cm = plt.get_cmap('viridis')
for s in seasons:
    g = kr[kr.season == s].sort_values('date')
    x = (g.date - pd.Timestamp(f'{s}-09-01')).dt.days / 7
    if s in DISRUPTED:
        continue
    lw, col, z = (2.6, '#d62728', 5) if s == max(seasons) else ((2.0, '#ff7f0e', 4) if s == max(seasons) - 1 else
                                                                (0.8, cm((s - 2005) / 16), 1))
    ax[0].plot(x, g.ili, color=col, lw=lw, zorder=z, label=f'{s}-{str(s+1)[2:]}' if s >= max(seasons) - 1 else None)
ax[0].set_xlim(-9, 43); ax[0].set_xlabel('Weeks from September 1'); ax[0].set_ylabel('ILI per 1,000 outpatient visits')
ax[0].set_title('A. Korea all-age ILI by season'); ax[0].legend(frameon=False)
xt = [0, 4.3, 8.7, 13, 17.4, 21.7, 26]
ax[0].set_xticks(xt, ['Sep', 'Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar'])
t2 = tab[~tab.start_year.isin(DISRUPTED | PANDEMIC)]
ax[1].plot(t2.start_year, t2.lab_onset_weeks_after_sep1, 'o-', label='Lab onset (positivity ≥10%)', color='#1f77b4')
ax[1].plot(t2.start_year, t2.peak_weeks_after_sep1, 's--', label='Peak (ILI)', color='#7f7f7f')
ax[1].axhline(0, color='k', lw=0.6)
ax[1].set_yticks([-4.3, 0, 4.3, 8.7, 13, 17.4, 21.7], ['Aug', 'Sep', 'Oct', 'Nov', 'Dec', 'Jan', 'Feb'])
ax[1].invert_yaxis(); ax[1].set_xlabel('Season start year'); ax[1].set_title('B. Onset and peak timing')
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(F / 'step2_korea_timing.png', dpi=200); fig.savefig(F / 'step2_korea_timing.pdf')
