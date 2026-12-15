"""EID v30 audit item 9: per-system inventory of the multinational corpus (korea_six_models_20261123/inputs/pretrain_big.csv,
69 systems) with NH flag (pretrain_bignh.csv), use in the external-evaluation corpus (external_six_models_20261123, 44 systems,
< 2022-01-03), and the L1/L2 persistence evaluation (l1_l2_full_corpus_20261202/external_inventory.csv)."""
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parents[1] / 'csv'
big = pd.read_csv(ROOT / 'korea_six_models_20261123/inputs/pretrain_big.csv', parse_dates=['date'])
nh = set(pd.read_csv(ROOT / 'korea_six_models_20261123/inputs/pretrain_bignh.csv', usecols=['country']).country)
ext = set(pd.read_csv(ROOT / 'external_six_models_20261123/inputs/pretrain_big.csv', usecols=['country']).country)
l12 = pd.read_csv(ROOT / 'l1_l2_full_corpus_20261202/external_inventory.csv')
def source(s):
    if s.startswith('FluID|'): return ('WHO FluID (who_fluid_epi.csv, snapshot file dated 2026-10-11)', 'ILI_CASE / ILI_OUTPATIENTS x 1000, all ages', 'per 1,000 outpatients')
    if s.startswith('CDC|'): return ('US CDC ILINet HHS region (cdc_ilinet_hhs.csv, file dated 2026-10-12)', 'weighted ILI (wILI)', '% of visits')
    if s == 'USA': return ('US CDC ILINet national (database/multicountry_ili_weekly.csv)', 'ILINet ILI', '% of visits')
    if s == 'HongKong': return ('Hong Kong CHP (database/china_data.csv)', 'ILI consultation rate (source-specific)', 'source-specific')
    if s == 'Japan': return ('Japan (database/japan_data.csv)', 'ILI sentinel', 'source-specific (see database/README_datasets.md)')
    return ('ECDC ERVISS (github.com/EU-ECDC/Respiratory_viruses_weekly_data)', 'ILI sentinel consultation rate', 'per 100,000 population')
rows = []
for s, g in big.groupby('country'):
    g = g.sort_values('date')
    grid = pd.date_range(g.date.min(), g.date.max(), freq='7D') if g.date.diff().dropna().eq(pd.Timedelta(days=7)).all() else None
    src, ind, unit = source(s)
    li = l12[l12.system == s]
    cname = s.split('|')[-1]
    if s.startswith('CDC|'): cname = 'United States (HHS region)'
    rows.append(dict(system_id=s, country_region=cname, source=src, indicator=ind, unit=unit,
                     start_date=str(g.date.min().date()), end_date=str(g.date.max().date()), weekday_label=g.date.dt.day_name().mode().iat[0],
                     rows=len(g), ili_observed=int(g.ili.notna().sum()), valid_observations=int(g.valid.sum()),
                     missing_rate=float(1 - g.ili.notna().mean()), covid_mask_applied='2020-W14..2022-W22 set to NaN',
                     hemisphere_nh_temperate_corpus=s in nh, in_external_eval_corpus_lt_2022_01_03=s in ext,
                     korea_pretraining_eligible='yes (all folds; rows <= fold cutoff)',
                     l1l2_status=li.status.iat[0] if len(li) else 'not listed', l1l2_paired_points=int(li.paired_points.iat[0]) if len(li) else 0))
I = pd.DataFrame(rows)
I.to_csv(OUT / 'surveillance_system_inventory.csv', index=False)
us = I.system_id.str.startswith('CDC|') | (I.system_id == 'USA')
print('systems', len(I), 'valid obs', I.valid_observations.sum(), 'NH systems', I.hemisphere_nh_temperate_corpus.sum(),
      'NH valid', I[I.hemisphere_nh_temperate_corpus].valid_observations.sum())
print('countries (HHS regions folded into USA):', len(I) - 10)
print(I.source.str.split(' ').str[:2].str.join(' ').value_counts())
print('external corpus systems', I.in_external_eval_corpus_lt_2022_01_03.sum(), 'l1l2 statuses', I.l1l2_status.value_counts().to_dict())
print('ERVISS earliest start', I[I.source.str.startswith('ECDC')].start_date.min(), 'ERVISS systems', I.source.str.startswith('ECDC').sum())
