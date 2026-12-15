"""Score-free source/coverage audit for new-country external validation.

Only official clinical ILI series are prepared. No fitting or scoring occurs.
"""
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from fetch_candidates import SOURCES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLE = 'urn:oasis:names:tc:opendocument:xmlns:table:1.0'
OFFICE = 'urn:oasis:names:tc:opendocument:xmlns:office:1.0'
NS = {'t': TABLE}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')


def ods_tables(path):
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read('content.xml'))
    result = {}
    for table in root.findall('.//t:table', NS):
        rows = []
        for row in table.findall('t:table-row', NS):
            cells = []
            for cell in row:
                if cell.tag not in {f'{{{TABLE}}}table-cell', f'{{{TABLE}}}covered-table-cell'}:
                    continue
                value = cell.get(f'{{{OFFICE}}}value', ''.join(cell.itertext()).strip())
                repeat = min(int(cell.get(f'{{{TABLE}}}number-columns-repeated', 1)), 32-len(cells))
                cells.extend([value] * repeat)
                if len(cells) == 32:
                    break
            # Ignore repeated empty worksheet tails, but preserve populated rows.
            if any(cells):
                repeat = int(row.get(f'{{{TABLE}}}number-rows-repeated', 1))
                if repeat > 1000:
                    raise ValueError('Unexpected populated repeated rows')
                rows.extend([cells] * repeat)
        result[table.get(f'{{{TABLE}}}name')] = rows
    return result


def seasonal_table(rows, source, start_week, stop_after_first=False):
    output = []
    header = None
    for row in rows:
        if row[0] == 'Week number':
            if header is not None and stop_after_first:
                break
            header = row
            continue
        if header is None:
            continue
        if not re.fullmatch(r'\d{1,2}', row[0]):
            if stop_after_first and output:
                break
            continue
        week = int(row[0])
        for i, name in enumerate(header[1:], start=1):
            match = re.fullmatch(r'(\d{4}) to (\d{4})', name)
            if not match:
                continue
            season = int(match[1])
            if season < 2017:
                continue
            year = season if week >= start_week else season+1
            raw_value = row[i]
            if raw_value in ('', '[z]', '[x]', '[c]', '[u]'):
                value = np.nan
            else:
                value = float(raw_value)
            try:
                day = date.fromisocalendar(year, week, 1)
            except ValueError:
                if pd.notna(value):
                    raise ValueError(f'Populated invalid ISO week: {year}-W{week}')
                continue
            output.append(dict(date=day, ili=value, source=source))
    return output


def england():
    # Precedence is publication vintage, independent of values or model errors.
    old = 'uk_annual_2022_2023.ods'
    annual = 'uk_annual_2025_2026.ods'
    weekly = 'uk_weekly_2026_46.ods'
    old_rows = ods_tables(HERE/'raw'/old)['Table_10-13__Primary_care_ILI']
    assert 'England (RCGP)' in old_rows[2][0]
    records = seasonal_table(old_rows, old, 40, stop_after_first=True)
    annual_rows = ods_tables(HERE/'raw'/annual)['Figure_13']
    assert 'RCGP' in annual_rows[0][0] and 'England' in annual_rows[0][0]
    records.extend(seasonal_table(annual_rows, annual, 27))
    weekly_rows = ods_tables(HERE/'raw'/weekly)['Figure_20']
    assert 'RCGP ILI' in weekly_rows[0][0] and 'England' in weekly_rows[0][0]
    header_found = False
    for row in weekly_rows:
        if row[:4] == ['Date', 'Season', 'Week number', 'ILI rate']:
            header_found = True
            continue
        if not header_found:
            continue
        day = pd.to_datetime(row[0], format='%d %B %Y')
        assert day.dayofweek == 0 and day.isocalendar().week == int(row[2])
        records.append(dict(date=day.date(), ili=float(row[3]), source=weekly))
    assert header_found
    all_rows = pd.DataFrame(records)
    all_rows['priority'] = all_rows.source.map({old: 0, annual: 1, weekly: 2})
    assert not all_rows.duplicated(['date', 'source']).any()
    all_rows.to_csv(HERE/'audit/england_all_vintages.csv', index=False)
    observed = all_rows[all_rows.ili.notna()].copy()
    overlap = observed.groupby('date').ili.agg(['size', 'min', 'max'])
    overlap['difference'] = overlap['max'] - overlap['min']
    overlap[overlap['size'] > 1].to_csv(HERE/'audit/england_vintage_comparison.csv')
    selected = observed.sort_values(['date', 'priority']).drop_duplicates('date', keep='last')
    selected = selected.assign(country='United Kingdom', jurisdiction='England', age_group='total',
                               unit='ILI consultations per 100000 registered population')
    return selected.drop(columns='priority'), dict(
        overlapping_weeks=int((overlap['size'] > 1).sum()),
        changed_weeks=int((overlap['difference'] > 1e-12).sum()),
        precedence=[weekly, annual, old],
        notes='Latest available nonmissing official value; older values retained only for absent history. No averaging across vintages.')


def switzerland():
    x = pd.read_csv(HERE/'raw/swiss_ili.csv')
    x = x[(x.valueCategory == 'consultations') & (x.temporal_type == 'week') &
          (x.georegion == 'CH') & (x.georegion_type == 'country') & (x.sex == 'all') &
          x.agegroup.isin(['0 - 4', '5 - 14', '15 - 29', '30 - 64', '65+', 'all'])].copy()
    assert not x.duplicated(['temporal', 'agegroup']).any()
    assert x.dataComplete.eq(True).all()
    x['date'] = [date.fromisocalendar(int(s[:4]), int(s[-2:]), 1) for s in x.temporal]
    x['age_group'] = x.agegroup.replace({'all': 'total'}).str.replace(' ', '', regex=False)
    x['ili'] = x.incValue  # Published population-based ILI incidence, not PCR positivity.
    x['unit'] = 'ILI consultations per 100000 population'
    x['country'] = 'Switzerland'
    x['jurisdiction'] = 'Switzerland'
    x['source'] = 'swiss_ili.csv'
    return x[['country', 'jurisdiction', 'age_group', 'date', 'ili', 'unit', 'source']]


def canonical(label):
    label = str(label)
    if label.startswith('FluID|'):
        label = label[6:]
    if label.startswith('CDC|'):
        return 'USA'
    label = label.split('|')[0]
    aliases = {'United States of America': 'USA', 'China, Hong Kong SAR': 'HongKong',
               'United Kingdom of Great Britain and Northern Ireland': 'United Kingdom',
               'England': 'United Kingdom', 'Scotland': 'United Kingdom',
               'Wales': 'United Kingdom', 'Northern Ireland': 'United Kingdom',
               'UK': 'United Kingdom', 'Taipei': 'Taiwan'}
    return aliases.get(label, label)


def source_audit():
    files = subprocess.check_output(['rg', '--files', '-g', 'pretrain*.csv',
                                     '-g', '*external*pred*.csv'], cwd=ROOT, text=True).splitlines()
    records = []
    used = set()
    for relative in sorted(files):
        path = ROOT/relative
        columns = pd.read_csv(path, nrows=0).columns
        col = next((c for c in ('country', 'series') if c in columns), None)
        if col is None:
            continue
        labels = sorted(pd.read_csv(path, usecols=[col])[col].dropna().astype(str).unique())
        normalized = sorted({canonical(s) for s in labels})
        used.update(normalized)
        records.append(dict(path=relative, sha256=sha(path), column=col, labels=labels,
                            canonical_labels=normalized))
    raw_path = ROOT/'rerun_1011/data/corpus_raw/who_fluid_epi.csv'
    raw = pd.read_csv(raw_path, usecols=['COUNTRY_AREA_TERRITORY', 'ISO_WEEKSTARTDATE'])
    raw['country'] = raw.COUNTRY_AREA_TERRITORY.map(canonical)
    candidates = {}
    for country in ['Switzerland', 'United Kingdom', 'Portugal', 'New Zealand']:
        g = raw[raw.country == country]
        candidates[country] = dict(
            found_in_examined_pretraining_or_evaluation_labels=country in used,
            already_present_in_unfiltered_WHO_download=not g.empty,
            raw_rows=len(g), raw_first=g.ISO_WEEKSTARTDATE.min() if len(g) else None,
            raw_last=g.ISO_WEEKSTARTDATE.max() if len(g) else None)
    write_json(HERE/'audit/source_audit.json', dict(
        files=records, candidates=candidates, prior_WHO_file_sha256=sha(raw_path),
        scope='Available labeled panels and external prediction files only. Raw WHO presence is not fitted inclusion; absence of undocumented human access is not established.'))
    assert not candidates['Switzerland']['found_in_examined_pretraining_or_evaluation_labels']
    assert not candidates['United Kingdom']['found_in_examined_pretraining_or_evaluation_labels']
    return candidates


def prepare_panel(panel):
    pieces = []
    for (country, jurisdiction, age), g in panel.groupby(['country', 'jurisdiction', 'age_group']):
        g = g.copy()
        g['date'] = pd.to_datetime(g.date)
        assert not g.date.duplicated().any()
        assert (g.ili.dropna() >= 0).all() and np.isfinite(g.ili.dropna()).all()
        grid = pd.date_range(g.date.min(), g.date.max(), freq='W-MON')
        g = g.set_index('date').reindex(grid).rename_axis('date').reset_index()
        g['country'], g['jurisdiction'], g['age_group'] = country, jurisdiction, age
        g['unit'] = g.unit.dropna().iloc[0]
        iso = g.date.dt.isocalendar()
        g['iso_year'], g['iso_week'] = iso.year.astype(int), iso.week.astype(int)
        g['season'] = np.where(g.iso_week >= 36, g.iso_year, g.iso_year-1)
        g['role'] = np.select([g.season < 2022, g.season == 2022, g.season == 2023,
                               g.season.isin([2024, 2025])], ['train','tune','calibration','test'], default='outside')
        yw = g.iso_year*100 + g.iso_week
        g['covid_mask'] = yw.between(202014, 202222)
        g['ili_observed'] = g.ili
        g.loc[g.covid_mask, 'ili'] = np.nan
        g['primary_series'] = country != 'Switzerland' or age != 'total'
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def coverage(panel):
    rows = []
    for (country, age, season), g in panel.groupby(['country', 'age_group', 'season']):
        start, end = pd.Timestamp(date.fromisocalendar(int(season),36,1)), pd.Timestamp(date.fromisocalendar(int(season)+1,36,1))
        expected = len(pd.date_range(start, end, freq='W-MON', inclusive='left'))
        rows.append(dict(country=country, age_group=age, season=int(season), role=g.role.iloc[0],
                         expected_weeks=expected, grid_weeks=len(g),
                         observed_weeks=int(g.ili_observed.notna().sum()),
                         covid_masked_weeks=int(g.covid_mask.sum()),
                         usable_weeks=int(g.ili.notna().sum()),
                         complete=bool(len(g)==expected and g.ili.notna().all())))
    return pd.DataFrame(rows)


def main():
    for name in ['audit', 'prepared']:
        (HERE/name).mkdir(exist_ok=True)
    for name in SOURCES:
        raw = HERE/'raw'/name
        path = raw.with_suffix(raw.suffix + '.metadata.json')
        metadata = json.loads(path.read_text())
        assert sha(raw) == metadata['sha256'], f'Changed raw file: {raw}'
    source = source_audit()
    uk, vintage = england()
    panel = prepare_panel(pd.concat([switzerland(), uk], ignore_index=True))
    panel.to_csv(HERE/'prepared/candidate_weekly_panel.csv', index=False)
    cov = coverage(panel)
    cov.to_csv(HERE/'audit/season_coverage.csv', index=False)
    assert cov[cov.role.isin(['tune', 'calibration', 'test'])].complete.all()
    counts = []
    for (country, age), g in panel.groupby(['country', 'age_group']):
        train = g[(g.role=='train') & g.ili.notna()]
        test = g[g.role=='test']
        assert len(test)==104 and test.ili.notna().all(), (country,age,'Incomplete test')
        # Conservative raw-history availability for 16 inputs, 12 trailing-peak
        # observations including the one-week delay, and four future targets.
        n_train_windows = 0
        n_tune_windows = 0
        for t in range(27, len(g)-4):
            history = g.iloc[t-27:t+1]
            targets = g.iloc[t+1:t+5]
            if history.ili.notna().all() and targets.ili.notna().all():
                n_train_windows += int(targets.role.eq('train').all())
                n_tune_windows += int(targets.role.eq('tune').all())
        counts.append(dict(country=country, age_group=age, first=str(g.date.min().date()),
                           last=str(g.date.max().date()), observed_weeks=int(g.ili_observed.notna().sum()),
                           train_observed_weeks=len(train), train_sd=float(train.ili.std(ddof=0)),
                           conservative_train_windows=n_train_windows, conservative_tune_windows=n_tune_windows,
                           test_weeks=len(test), primary_series=bool(g.primary_series.iloc[0])))
        assert len(train)>=150 and n_train_windows>0 and n_tune_windows>0 and train.ili.std()>0
    pd.DataFrame(counts).to_csv(HERE/'audit/series_coverage.csv', index=False)
    write_json(HERE/'audit/preparation.json', dict(
        status='data_prepared_not_trained', source_audit=source, england_vintage=vintage,
        series=counts, test_seasons=[2024,2025], test_weeks_per_series=104,
        checks=['raw file hashes','duplicate source/date keys','valid ISO weeks',
                'national/age/sex filters','nonnegative finite observed targets',
                'no target imputation','complete test grid','pretraining/evaluation label audit'],
        limitations=['This is not the model tensor leakage audit.',
                     'Historical release-time availability has not been reconstructed.',
                     'England is one UK surveillance jurisdiction, not four countries.',
                     'Previously downloaded WHO raw records exist for both jurisdictions.'],
        artifact_hashes={str(p.relative_to(HERE)):sha(p) for p in [
            HERE/'prepared/candidate_weekly_panel.csv', HERE/'prepare_candidates.py', HERE/'fetch_candidates.py']}))
    print(pd.DataFrame(counts).to_string(index=False))
    print('No model fitting or performance scoring performed.')


if __name__ == '__main__':
    main()
