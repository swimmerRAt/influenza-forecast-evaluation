"""Step 3 (H3): do influenza epidemics in neighbouring Asian countries precede those in South Korea?

Indicators (weekly):
  KOR, CHN, THA, PHL, HKG(2015+)  FluNet influenza positivity (%) where >=10 specimens
  JPN                             FluNet weekly influenza-positive count; specimen totals not reported
  HKG                             positivity from 2015 only (specimen totals missing before 2015)
  TWN                             Taiwan CDC NHI outpatient ILI (% of visits), all ages
Periods: pre-pandemic 2010-07-05 to 2020-01-27; post-pandemic 2022-07-04 onward (COVID-19 disruption excluded).

Analyses
  1. Cross-correlation: corr(country_{t-k}, Korea_t), k=-12..+12 weeks, on each series standardised within period.
     k>0 means the country leads Korea. 95% CI of the best lag by moving-block bootstrap (8-week blocks, 1,000 reps).
  2. Season onset: per season (early July-June), first week reaching 50% of that season's peak (half-maximum rise).
     Lead = Korea onset - country onset (weeks; >0 = country earlier).
  3. Consistency: number of seasons with lead > 0, median and IQR of lead.
  4. Subtype timing for 2025-26 (A(H3N2)) and 2026-27 (A(H1N1)pdm09): week the subtype count first reached 25% of its
     season maximum (FluNet countries only).
This is an ecological, descriptive analysis; it does not establish transmission direction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D, R, F = ROOT / 'data', ROOT / 'results', ROOT / 'figures'
rng = np.random.default_rng(20261207)

fn = pd.read_csv(D / 'flunet_positivity.csv', parse_dates=['date'])
tw = pd.read_csv(D / 'taiwan_ili_allage.csv', parse_dates=['date'])
NAMES = {'KOR': 'South Korea', 'CHN': 'China', 'HKG': 'Hong Kong', 'JPN': 'Japan', 'TWN': 'Taiwan',
         'THA': 'Thailand', 'PHL': 'Philippines'}
PERIODS = {'pre-pandemic (2010-2020)': ('2010-07-05', '2020-01-27'),
           'post-pandemic (2022-2026)': ('2022-07-04', '2026-12-31')}


def series(code):
    """Weekly activity series on a common Monday index; label which indicator was used."""
    if code == 'TWN':
        s = tw.set_index('date').ili_pct
        return s, 'ILI % (Taiwan CDC)'
    g = fn[fn.COUNTRY_CODE == code].set_index('date').sort_index()
    if code == 'JPN':
        return g.INF_ALL, 'positives (count)'
    if code == 'HKG':
        return g.positivity.where(g.index >= '2015-01-01'), 'positivity % (2015+)'
    return g.positivity, 'positivity %'


S = {}
for c in NAMES:
    s, lab = series(c)
    s.index = s.index - pd.to_timedelta(s.index.weekday, unit='D')  # align to Monday
    S[c] = (s[~s.index.duplicated()].asfreq('W-MON'), lab)


def z(x):
    return (x - x.mean()) / x.std()


def ccf(a, b, lags):
    out = {}
    for k in lags:
        x, y = a.shift(k), b
        m = x.notna() & y.notna()
        out[k] = np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 30 else np.nan
    return pd.Series(out)


lags = range(-12, 13)
ccf_rows, curves = [], {}
for pname, (a, b) in PERIODS.items():
    kor = z(S['KOR'][0][a:b])
    for c in NAMES:
        if c == 'KOR':
            continue
        x = S[c][0].reindex(kor.index)
        if x.notna().sum() < 52:
            continue
        x = z(x)
        cc = ccf(x, kor, lags)
        curves[(pname, c)] = cc
        best = int(cc.idxmax())
        # moving-block bootstrap of week indices (8-week blocks)
        idx = np.arange(len(kor)); nb = len(idx) // 8 + 1; bl = []
        for _ in range(1000):
            starts = rng.integers(0, len(idx) - 8, nb)
            take = np.concatenate([np.arange(s0, s0 + 8) for s0 in starts])[:len(idx)]
            pairs = {}
            for k in lags:
                xs = x.shift(k).to_numpy()[take]; ys = kor.to_numpy()[take]
                m = ~np.isnan(xs) & ~np.isnan(ys)
                pairs[k] = np.corrcoef(xs[m], ys[m])[0, 1] if m.sum() > 30 else np.nan
            bl.append(max(pairs, key=lambda k: -np.inf if np.isnan(pairs[k]) else pairs[k]))
        lo, hi = np.percentile(bl, [2.5, 97.5])
        ccf_rows.append(dict(period=pname, country=NAMES[c], indicator=S[c][1], best_lag_weeks=best,
                             lag_95ci=f'{lo:.0f} to {hi:.0f}', r_at_best=cc[best], r_at_0=cc[0],
                             n_weeks=int((x.notna() & kor.notna()).sum())))
ccf_tab = pd.DataFrame(ccf_rows)
ccf_tab.to_csv(R / 'step3_ccf.csv', index=False)


# ---- season onset (half-maximum rise) per country
def season_of(d):
    return d.year if d.month >= 7 else d.year - 1


on_rows = []
for c in NAMES:
    s = S[c][0].dropna()
    for yr in list(range(2010, 2020)) + list(range(2022, 2027)):
        g = s[(s.index >= f'{yr}-07-01') & (s.index < f'{yr + 1}-07-01')]
        if len(g) < (20 if yr == 2026 else 40):
            continue
        base = g.min(); pk = g.idxmax(); half = base + 0.5 * (g.max() - base)
        before = g[:pk]
        onset = before[before >= half].index.min()
        on_rows.append(dict(country=c, season=yr, onset=onset, peak=pk))
on = pd.DataFrame(on_rows)
kor_on = on[on.country == 'KOR'].set_index('season')
lead = on[on.country != 'KOR'].join(kor_on[['onset', 'peak']], on='season', rsuffix='_kor')
lead['onset_lead_weeks'] = (lead.onset_kor - lead.onset).dt.days / 7
lead['peak_lead_weeks'] = (lead.peak_kor - lead.peak).dt.days / 7
lead.to_csv(R / 'step3_season_onsets.csv', index=False)

cons = []
for c, g in lead.dropna(subset=['onset_lead_weeks']).groupby('country'):
    for pname, sel in [('pre', g.season <= 2019), ('post', g.season >= 2022), ('all', g.season > 0)]:
        x = g[sel].onset_lead_weeks
        if len(x):
            cons.append(dict(country=NAMES[c], period=pname, seasons=len(x), country_earlier=int((x > 0).sum()),
                             same_week=int((x == 0).sum()), median_lead=x.median(),
                             iqr=f'{x.quantile(.25):.0f} to {x.quantile(.75):.0f}'))
cons = pd.DataFrame(cons)
cons.to_csv(R / 'step3_consistency.csv', index=False)

# ---- subtype timing in the two most recent seasons
sub_rows = []
for yr, col, lab in [(2025, 'AH3', 'A(H3N2)'), (2026, 'AH1N12009', 'A(H1N1)pdm09')]:
    for c in ['KOR', 'CHN', 'HKG', 'JPN', 'THA', 'PHL']:
        g = fn[(fn.COUNTRY_CODE == c) & (fn.date >= f'{yr}-04-01') & (fn.date < f'{yr + 1}-04-01')].set_index('date')[col]
        g = g.dropna()
        if g.sum() < 20:
            sub_rows.append(dict(season=f'{yr}-{str(yr+1)[2:]}', subtype=lab, country=NAMES[c], first_25pct_week=None,
                                 peak_week=None, season_total=int(g.sum()))); continue
        sm = g.rolling(3, center=True, min_periods=1).mean()
        sub_rows.append(dict(season=f'{yr}-{str(yr+1)[2:]}', subtype=lab, country=NAMES[c],
                             first_25pct_week=sm[sm >= 0.25 * sm.max()].index.min().date(),
                             peak_week=sm.idxmax().date(), season_total=int(g.sum())))
sub = pd.DataFrame(sub_rows)
sub.to_csv(R / 'step3_subtype_timing.csv', index=False)

# ---- report
L = ['# Step 3 (H3). Do epidemics in neighbouring Asian countries precede those in South Korea?', '',
     'Positive lag/lead = the other country earlier than South Korea. Ecological and descriptive; not evidence of transmission direction.', '',
     '## 3.1 Cross-correlation with South Korea', '',
     '| Period | Country | Indicator | Best lag (wk) | 95% CI | r at best lag | r at lag 0 | Weeks |', '|---|---|---|---:|---|---:|---:|---:|']
for r in ccf_tab.itertuples():
    L.append(f'| {r.period} | {r.country} | {r.indicator} | {r.best_lag_weeks:+d} | {r.lag_95ci} | {r.r_at_best:.2f} | {r.r_at_0:.2f} | {r.n_weeks} |')
L += ['', '## 3.2 Season onset lead (half-maximum rise), consistency across seasons', '',
      '| Country | Period | Seasons | Country earlier | Same week | Median lead (wk) | IQR |', '|---|---|---:|---:|---:|---:|---|']
for r in cons.itertuples():
    L.append(f'| {r.country} | {r.period} | {r.seasons} | {r.country_earlier} | {r.same_week} | {r.median_lead:+.1f} | {r.iqr} |')
L += ['', '## 3.3 Subtype timing, 2025-26 and 2026-27 (first week ≥25% of season maximum, 3-wk smoothed)', '',
      '| Season | Subtype | Country | First ≥25% week | Peak week | Positives |', '|---|---|---|---|---|---:|']
for r in sub.itertuples():
    L.append(f'| {r.season} | {r.subtype} | {r.country} | {r.first_25pct_week} | {r.peak_week} | {r.season_total} |')
(R / 'STEP3_H3_RESULTS.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cols = {'CHN': '#d62728', 'HKG': '#ff7f0e', 'JPN': '#2ca02c', 'TWN': '#9467bd', 'THA': '#8c564b', 'PHL': '#17becf'}
for i, pname in enumerate(PERIODS):
    for c, col in cols.items():
        if (pname, c) in curves:
            ax[i].plot(list(lags), curves[(pname, c)].values, color=col, label=NAMES[c])
    ax[i].axvline(0, color='k', lw=0.6); ax[i].set_title(f'{"AB"[i]}. {pname}')
    ax[i].set_xlabel('Lag (weeks; >0 = country leads South Korea)'); ax[i].set_ylabel('Cross-correlation')
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(F / 'step3_ccf.png', dpi=200); fig.savefig(F / 'step3_ccf.pdf')

fig, axs = plt.subplots(7, 1, figsize=(10, 10), sharex=True)
for a_, c in zip(axs, NAMES):
    s = S[c][0]['2022-07-01':]
    a_.plot(s.index, s.values, color='k' if c == 'KOR' else cols[c], lw=1)
    a_.set_ylabel(NAMES[c], rotation=0, ha='right', fontsize=8)
    for yr in (2025, 2026):
        a_.axvspan(pd.Timestamp(f'{yr}-08-15'), pd.Timestamp(f'{yr}-10-15'), color='0.9', zorder=0)
axs[-1].set_xlabel('Week'); fig.suptitle('Weekly influenza activity, July 2022–November 2026 (shaded: mid-Aug to mid-Oct)')
fig.tight_layout(); fig.savefig(F / 'step3_series_post.png', dpi=200); fig.savefig(F / 'step3_series_post.pdf')
