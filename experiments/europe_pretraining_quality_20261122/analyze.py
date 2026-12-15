"""Reproducible data fitness audit; no model fitting or production input writes.

Reuses hash-verified downloads from the immediately preceding historical audit.
Runs the exact archived feature builder and clean_windows function via AST,
without importing training modules or creating files in archived run folders.
"""
from pathlib import Path
from types import SimpleNamespace
from datetime import date, timedelta
import ast
import hashlib
import json
import os
import shutil

os.environ.setdefault('MPLCONFIGDIR', '/tmp/europe_quality_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
OLD = ROOT / 'docs/europe_history_audit_20261122'
SOURCE = ROOT / 'external_multicountry_20261119/run_four_20261119/source'
FEATURES = ['ili', 'delta_ili', 'week_sin', 'week_cos', 'days_since_peak', 'ili_lag1', 'ili_lag2', 'ili_lag3']
CFG = SimpleNamespace(seq_len=16, pred_len=4,
                      lag_map={c: 1 for c in FEATURES if c not in ['week_sin', 'week_cos']})
for sub in ['raw', 'prepared', 'results', 'figures', 'source']:
    (OUT / sub).mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_function(path, name, namespace):
    """Execute only the original function definition; record the whole source hash."""
    tree = ast.parse(path.read_text())
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    mod = ast.Module(body=[node], type_ignores=[])
    exec(compile(mod, str(path), 'exec'), namespace)
    return namespace[name]


feature_path = ROOT / 'external_multicountry_20261119/run_four.py'
window_path = SOURCE / 'experiment.py'
features = exact_function(feature_path, 'features', {'np': np})
clean_windows = exact_function(window_path, 'clean_windows',
                               {'np': np, 'pd': pd, 'T': SimpleNamespace(FEATURES=FEATURES)})
shutil.copy2(feature_path, OUT / 'source/run_four.py')
shutil.copy2(window_path, OUT / 'source/experiment.py')


def copy_input(path, name, expected=None, url=None):
    actual = sha(path)
    if expected is not None:
        assert actual == expected, (path, 'input hash mismatch')
    dest = OUT / 'raw' / name
    shutil.copy2(path, dest)
    return dict(file=str(dest.relative_to(OUT)), sha256=actual, url=url,
                original_path=str(path.relative_to(ROOT)), bytes=dest.stat().st_size)


def epi_start(yw):
    """CDC Sunday-start calendar documented by Delphi; preserve original code too."""
    y, w = divmod(int(yw), 100)
    jan4 = date(y, 1, 4)
    start = jan4 - timedelta(days=(jan4.weekday() + 1) % 7)
    d = start + timedelta(weeks=w-1)
    if not 1 <= w <= 53:
        raise ValueError(yw)
    return pd.Timestamp(d)


def iso_start(yw):
    y, w = divmod(int(yw), 100)
    return pd.Timestamp(date.fromisocalendar(y, w, 1))


def longest_run(valid):
    best = now = 0
    for ok in valid:
        now = now + 1 if ok else 0
        best = max(best, now)
    return best


def week_grid(g, day):
    assert not g.date.duplicated().any()
    return g.set_index('date').reindex(pd.date_range(g.date.min(), g.date.max(), freq='W-' + day)).rename_axis('date').reset_index()


def profile(g, source, country, age, day):
    vals = pd.to_numeric(g.ili, errors='coerce')
    good = vals.notna() & np.isfinite(vals) & vals.ge(0)
    duplicate_keys = int(g.duplicated('date').sum())
    assert duplicate_keys == 0, (source, country, age)
    grid = week_grid(g.assign(ili=vals), day)
    v = grid.ili.notna() & np.isfinite(grid.ili) & grid.ili.ge(0)
    return dict(source=source, country=country, age_group=age, rows=len(g),
                first=str(g.date.min().date()), last=str(g.date.max().date()),
                expected_weeks=len(grid), absent_weeks=len(grid)-len(g),
                absent_pct=round(100*(len(grid)-len(g))/len(grid), 2),
                duplicate_keys=duplicate_keys, invalid_values=int((~good).sum()),
                negative_values=int(vals.lt(0).sum()), zero_values=int(vals.eq(0).sum()),
                min=float(vals.min()), median=float(vals.median()), max=float(vals.max()),
                std=float(vals.std()), longest_observed_run=longest_run(v),
                n_ge100=int(good.sum() >= 100))


def panel(g, label):
    g = g.copy()
    g['country'] = label
    g['iso_week'] = g.date.dt.isocalendar().week.astype(int)
    iso = g.date.dt.isocalendar()
    yw = iso.year*100 + iso.week
    g.loc[yw.between(202014, 202222) | ~np.isfinite(g.ili) | g.ili.lt(0), 'ili'] = np.nan
    return features(g)[['country', 'date', *FEATURES, 'valid']]


def window_diagnostic(g, case):
    """Independent counting, cross-checked against archived clean_windows below."""
    g = g.sort_values('date').reset_index(drop=True)
    n = len(g); cut = int(.85*n)
    valid = g.valid.to_numpy(bool) & np.isfinite(g.ili.to_numpy())
    fit_n = int(valid[:cut].sum())
    dates = g.date.to_numpy()
    ids = [[], []]; crossing = 0; before_split = 0
    for t in range(27, n-4):
        start, end = t-27, t+4
        if not valid[start:end+1].all():
            continue
        if not (np.diff(dates[start:end+1]) == np.timedelta64(7, 'D')).all():
            continue
        before_split += 1
        if end < cut:
            ids[0].append((start, end))
        elif start >= cut:
            ids[1].append((start, end))
        else:
            crossing += 1
    if fit_n < 32:
        ids = [[], []]
    if ids[0] and ids[1]:
        assert max(e for _, e in ids[0]) < min(s for s, _ in ids[1])
    return dict(case=case, country=g.country.iloc[0], calendar_rows=n,
                observed_ili=int(np.isfinite(g.ili).sum()), valid_feature_rows=int(valid.sum()),
                train_fit_rows=fit_n, longest_valid_run=longest_run(valid),
                split_date=str(g.date.iloc[cut].date()),
                windows_before_split=before_split, purged_crossing_windows=crossing,
                n_train=len(ids[0]), n_val=len(ids[1]))


def main():
    manifest = []
    github = json.loads((OLD / 'github_summary.json').read_text())
    for r in github:
        p = OLD / 'raw' / r['file']
        upstream = {'latest_ILIARIRates.csv': 'data/ILIARIRates.csv',
                    'snapshot_20231124.csv': 'data/snapshots/2023-11-24_ILIARIRates.csv',
                    'snapshot_20260424.csv': 'data/snapshots/2026-04-24_ILIARIRates.csv'}[r['file']]
        manifest.append(copy_input(p, p.name, r['sha256'],
            'https://api.github.com/repos/EU-ECDC/Respiratory_viruses_weekly_data/contents/' + upstream))
    dm = json.loads((OLD / 'delphi_manifest.json').read_text())
    delphi_parts = []
    for r in dm:
        p = OLD / 'raw' / f"delphi_{r['country']}.json"
        manifest.append(copy_input(p, p.name, r['sha256'], r['url']))
        rows = json.loads(p.read_text()).get('epidata', [])
        if rows:
            g = pd.DataFrame(rows).rename(columns={'incidence_rate': 'ili'})
            g['country'] = r['country']; g['age_group'] = 'total'
            g['date'] = g.epiweek.map(epi_start)
            g['iso_label_monday_sensitivity'] = g.epiweek.map(iso_start)
            g['source'] = 'ECDC_Delphi'; g['calendar'] = 'CDC_epiweek_per_API_documentation'
            delphi_parts.append(g)
    d = pd.concat(delphi_parts, ignore_index=True)
    assert len(d) == 1123 and d.country.nunique() == 20
    d.to_csv(OUT / 'prepared/delphi_observed.csv', index=False)
    profiles = []; windows = []; panels = []; missing = []
    for country, g in d.groupby('country'):
        profiles.append(profile(g, 'ECDC_Delphi', country, 'total', 'SUN'))
        grid = week_grid(g, 'SUN')
        absent = grid[grid.ili.isna()].copy()
        missing.extend(dict(country=country, date=str(x.date())) for x in absent.date)
        pp = panel(grid, 'ECDC_Delphi|' + country)
        panels.append(pp)
        windows.append(window_diagnostic(pp, 'delphi_weekly_grid'))
        # Also test the row-sparse representation used by some legacy builders.
        windows.append(window_diagnostic(panel(g, 'ECDC_Delphi|' + country), 'delphi_sparse_rows'))
        alt = g.copy(); alt['date'] = alt.iso_label_monday_sensitivity
        windows.append(window_diagnostic(panel(week_grid(alt, 'MON'), 'ECDC_Delphi|' + country), 'delphi_ISO_label_sensitivity'))
    dp = pd.concat(panels, ignore_index=True)
    dp.to_csv(OUT / 'prepared/delphi_candidate_panel.csv', index=False)
    pd.DataFrame(missing).to_csv(OUT / 'results/delphi_missing_weeks.csv', index=False)

    # GitHub pre-2022 ILI, preserving country x age rather than mixing totals and ages.
    snap = pd.read_csv(OUT / 'raw/snapshot_20260424.csv')
    snap = snap[(snap.indicator == 'ILIconsultationrate') & (snap.yearweek < '2022-W01')].copy()
    snap = snap.rename(columns={'countryname': 'country', 'age': 'age_group', 'value': 'ili'})
    snap['date'] = pd.to_datetime(snap.yearweek.str.replace('W', '', regex=False) + '-1', format='%G-%V-%u')
    assert len(snap) == 2173 and snap.country.nunique() == 24
    snap.to_csv(OUT / 'prepared/github_pre2022_ili.csv', index=False)
    for (country, age), g in snap.groupby(['country', 'age_group']):
        profiles.append(profile(g, 'ERVISS_20260424_pre2022', country, age, 'MON'))
        pp = panel(week_grid(g, 'MON'), 'ERVISS|' + country + '|' + age)
        windows.append(window_diagnostic(pp, 'github_2021_current_mask'))

    # France is a separately labelled alternative, not merged into Delphi/ECDC.
    fp = ROOT / 'external_country_candidates_20261122/raw/france_ili.csv'
    manifest.append(copy_input(fp, 'sentinelles_france.csv', url='https://www.sentiweb.fr/api/v1/datasets/rest/dataset?id=inc-3-PAY&span=all&$format=csv'))
    fr = pd.read_csv(fp, comment='#')
    assert (fr.indicator == 3).all() and fr.geo_insee.eq('FR').all()
    fr['date'] = fr.week.map(iso_start); fr['ili'] = pd.to_numeric(fr.inc100, errors='coerce')
    # Official metadata reports a surveillance change from 2020-W12.
    fr = fr[fr.week < 202012].sort_values('date').copy()
    profiles.append(profile(fr, 'Sentinelles_pre2020W12', 'France', 'total', 'MON'))
    fr.to_csv(OUT / 'prepared/france_pre2020W12_observed.csv', index=False)
    frp = panel(week_grid(fr, 'MON'), 'Sentinelles|France')
    frp.to_csv(OUT / 'prepared/france_pre2020W12_candidate_panel.csv', index=False)
    windows.append(window_diagnostic(frp, 'france_pre2020W12'))
    # Illustrative recency restriction, not selected by forecasting performance.
    recent = fr[fr.week >= 201001].copy()
    fr_recent = panel(week_grid(recent, 'MON'), 'Sentinelles|France_recent2010')
    fr_recent.to_csv(OUT / 'prepared/france_2010_pre2020W12_candidate_panel.csv', index=False)
    windows.append(window_diagnostic(fr_recent, 'france_2010_pre2020W12'))

    # A calendar-aligned overlap comparison; not proof of identical definitions.
    join = d[d.country.eq('France')][['epiweek', 'ili']].merge(fr[['week', 'ili']], left_on='epiweek', right_on='week', suffixes=('_delphi', '_sentinelles'))
    join['ratio'] = join.ili_delphi / join.ili_sentinelles.replace(0, np.nan)
    join.to_csv(OUT / 'results/france_source_comparison.csv', index=False)
    overlap = dict(n=len(join), correlation=float(join.ili_delphi.corr(join.ili_sentinelles)),
                   median_ratio=float(join.ratio.median()), ratio_min=float(join.ratio.min()),
                   ratio_max=float(join.ratio.max()), exact_matches=int(np.isclose(join.ili_delphi, join.ili_sentinelles).sum()))

    # Run the exact archived function against the actual current common corpus.
    # Reference target values set only affine scale; eligibility/counts do not depend on them.
    base_path = ROOT / 'external_multicountry_20261119/run_four_20261119/TW/inputs/pretrain_big.csv'
    base = pd.read_csv(base_path, parse_dates=['date'])
    Yref = np.array([[1., 2., 3., 4.], [2., 3., 4., 5.]])
    arrays, audit = clean_windows(base, CFG, Yref)
    base_counts = [len(a[0]) for a in arrays]
    archived = pd.read_csv(base_path.parents[1] / 'pretraining_split_A1.csv')
    assert base_counts == [int(archived.n_train.sum()), int(archived.n_val.sum())]
    checks = dict(archived_function_sha256=sha(window_path), feature_builder_sha256=sha(feature_path),
                  baseline_input_sha256=sha(base_path), baseline_counts=base_counts,
                  target_scaling='synthetic reference used for count-only audit; no target-model fit', cases={})
    try:
        clean_windows(dp, CFG, Yref)
        raise AssertionError('Unexpected usable Delphi standalone split')
    except ValueError as e:
        assert str(e) == 'Empty clean split'
        checks['delphi_standalone_error'] = str(e)
    for name, extra in [('delphi', dp), ('france_pre2020W12', frp), ('france_2010_pre2020W12', fr_recent)]:
        combined, ca = clean_windows(pd.concat([base, extra], ignore_index=True), CFG, Yref)
        counts = [len(a[0]) for a in combined]
        delta = [x-y for x, y in zip(counts, base_counts)]
        expected = pd.DataFrame(windows)
        expected = expected[expected.case.eq('delphi_weekly_grid' if name == 'delphi' else name)]
        assert delta == [int(expected.n_train.sum()), int(expected.n_val.sum())]
        if name == 'delphi':
            for (x, y), (xx, yy) in zip(arrays, combined):
                np.testing.assert_array_equal(x, xx)
                np.testing.assert_array_equal(y, yy)
        checks['cases'][name] = dict(combined_counts=counts, added_counts=delta)
        pd.DataFrame(ca).to_csv(OUT / f'results/archived_function_{name}_audit.csv', index=False)
    # Every staged source must be outside the target-country exclusion set.
    forbidden = ['Taiwan', 'Switzerland', 'Australia', 'United Kingdom', 'England', 'Scotland', 'Wales', 'Northern Ireland']
    assert not any(d.country.isin(forbidden)) and not any(snap.country.isin(forbidden))
    assert pd.to_datetime(d.release_date).max() < pd.Timestamp('2022-01-03')
    checks['delphi_all_release_dates_before_cutoff'] = True
    checks['baseline_counts_match_archived_real_run'] = True
    checks['production_inputs_unchanged'] = sha(base_path) == checks['baseline_input_sha256']
    (OUT / 'results/verification.json').write_text(json.dumps(checks, indent=2))
    pd.DataFrame(profiles).to_csv(OUT / 'results/quality_by_series.csv', index=False)
    pd.DataFrame(windows).to_csv(OUT / 'results/window_counts.csv', index=False)
    (OUT / 'results/france_comparison_summary.json').write_text(json.dumps(overlap, indent=2))
    (OUT / 'raw/manifest.json').write_text(json.dumps(manifest, indent=2))
    comparison = pd.DataFrame([
        dict(dataset='ERVISS GitHub 2021', countries=24, observed_rows=2173,
             train_windows=0, validation_windows=0, decision='Excluded by current COVID mask'),
        dict(dataset='ECDC Delphi 2018-2020', countries=20, observed_rows=1123,
             train_windows=0, validation_windows=0, decision='No sufficiently long uninterrupted history'),
        *[dict(dataset=name, countries=1,
               observed_rows=int(np.isfinite(frame.ili).sum()),
               train_windows=checks['cases'][name]['added_counts'][0],
               validation_windows=checks['cases'][name]['added_counts'][1],
               decision='Window-feasible; efficacy untested; do not mix duplicate French sources')
          for name, frame in [('france_pre2020W12', frp), ('france_2010_pre2020W12', fr_recent)]]])
    comparison.to_csv(OUT / 'results/fitness_summary.csv', index=False)

    # Scientific audit figure: gaps and consecutive-history constraint.
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={'width_ratios': [1.45, 1]})
    countries = sorted(d.country.unique())
    for i, country in enumerate(countries):
        g = d[d.country.eq(country)]
        axes[0].scatter(g.date, np.full(len(g), i), marker='s', s=12, color='#207b8c')
    axes[0].set_yticks(range(len(countries)), countries, fontsize=9)
    axes[0].invert_yaxis(); axes[0].set_title('Downloaded ECDC/Delphi observations')
    axes[0].set_xlabel('Week start (Delphi CDC calendar)')
    q = pd.DataFrame(profiles).query("source == 'ECDC_Delphi'").set_index('country').loc[countries]
    axes[1].barh(range(len(countries)), q.longest_observed_run, color='#207b8c')
    for i, n in enumerate(q.longest_observed_run): axes[1].text(n+.3, i, str(n), va='center', fontsize=8)
    axes[1].axvline(35, color='#b74a38', linestyle='--', label='35 consecutive observations needed*')
    axes[1].set_xlim(0, 38); axes[1].set_yticks(range(len(countries)), []); axes[1].invert_yaxis()
    axes[1].set_title('Longest uninterrupted run'); axes[1].set_xlabel('Weeks')
    axes[1].legend(loc='lower left', fontsize=8)
    fig.suptitle('Historical observations exist, but current pretraining yields zero windows', fontsize=14)
    fig.text(.03, .015, '* Current feature validity + 16-week input + 12-week dependency history + 4-week target; no gap filling.', fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .95])
    fig.savefig(OUT / 'figures/delphi_coverage.png', dpi=160)
    fig.savefig(OUT / 'figures/delphi_coverage.pdf')
    plt.close(fig)
    print(json.dumps(checks, indent=2))
    print('FRANCE_COMPARISON', overlap)
    print(pd.DataFrame(profiles).groupby('source').agg(series=('rows', 'size'), rows=('rows', 'sum'), missing=('absent_weeks', 'sum'), invalid=('invalid_values', 'sum'), duplicates=('duplicate_keys', 'sum')).to_string())


if __name__ == '__main__':
    main()
