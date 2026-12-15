# Data sources, terms and how to rebuild the input files

**No surveillance or weather data are redistributed in this repository**, neither the raw
downloads nor the processed model-input panels. The data belong to the providers listed below and
must be obtained from them under their terms. This file records, for every source used in the
paper, the provider, the address the data were downloaded from, the reuse terms found on the
provider's official pages, and the code and steps that turn the downloads into the files the
experiments read.

* `EXCLUDED_DATA.csv` lists every withheld file with its path, size, SHA-256 and provider. A file
  rebuilt by following this document can be compared with the one used in the paper by its hash;
  provider revisions after our download date will change the hash.
* `MISSING_DEPENDENCIES.md` (section 0) lists which commands need which of these files.
* The verification scripts in `reproduce/` need none of them.

Terms were read on the providers' official pages on 2026-12-15. "Confirmed" means an explicit
statement was found on an official page. "Not confirmed" means no dataset-specific statement could
be found or the page could not be read; it does not mean that reuse is forbidden. This summary is
not legal advice; the provider's current terms apply.

## 1. Reuse terms by provider

| Provider / data | Terms found | Official page | Status |
|---|---|---|---|
| **KDCA** (Korea Disease Control and Prevention Agency): weekly ILI by age group; weekly influenza bulletins | KDCA copyright policy: works fully owned by KDCA are opened under Korea Open Government Licence (KOGL) Type 1 (free use, source must be stated); unmarked items need prior agreement. The infectious-disease portal footer shows a KOGL mark but names no type for the ILI dataset. | <https://kdca.go.kr/kdca/3509/subview.do>; portal <https://dportal.kdca.go.kr> | General policy confirmed; type for the ILI dataset not confirmed |
| **KMA** (Korea Meteorological Administration): ASOS daily observations, Seoul station 108 | KMA open-data portal copyright policy: works fully owned by KMA may be used freely (KOGL Type 1); the source must be stated specifically. | <https://data.kma.go.kr/cmmn/static/staticPage.do?page=copyright> | General policy confirmed; per-dataset type not confirmed |
| **WHO FluNet** (virus detection) and **WHO FluID** (ILI) | The FluNet page names no licence. data.who.int terms: CC BY 4.0 with WHO additional terms. WHO data-policy terms: use for public-health purposes; datasets not to be used to promote a commercial enterprise. Neither document names FluNet or FluID. | <https://www.who.int/tools/flunet>; <https://data.who.int/redirect-pages/footer/learn-more/terms-and-conditions>; <https://www.who.int/about/policies/publishing/data-policy/terms-and-conditions> | Not confirmed for FluNet/FluID |
| **ECDC / WHO Europe ERVISS** | ECDC copyright notice: data may be downloaded and reproduced for commercial and non-commercial purposes with the source acknowledged. The GitHub data repository is labelled EUPL-1.2. | <https://www.ecdc.europa.eu/en/copyright>; <https://github.com/EU-ECDC/Respiratory_viruses_weekly_data> | Confirmed |
| **UKHSA** national flu and COVID-19 surveillance reports and data files | Open Government Licence v3.0 ("All content is available under the Open Government Licence v3.0, except where otherwise stated"). | <https://www.gov.uk/government/statistics/national-flu-and-covid-19-surveillance-reports-2026-to-2027-season> | Confirmed |
| **US CDC** FluView ILINet | CDC "Use of agency materials": CDC information is in the public domain and may be freely used or reproduced; attribution to CDC requested, no endorsement implied, content not altered. The page speaks of "information", not explicitly of datasets. | <https://www.cdc.gov/other/agencymaterials.html> | Confirmed (general) |
| **Taiwan CDC** NIDSS | data.gov.tw Open Government Data License 1.0 (compatible with CC BY 4.0, attribution required) is the platform default. The Taiwan CDC open-data portal could not be read. | <https://data.gov.tw/license>; <https://nidss.cdc.gov.tw> | Platform default confirmed; dataset not confirmed |
| **Swiss FOPH** Sentinella (IDD dashboard export) | No terms could be read (dashboard is a JavaScript application; FOPH and opendata.swiss pages unavailable). | <https://www.idd.bag.admin.ch> | Not confirmed |
| **Réseau Sentinelles** (France, Sentiweb) | Sentiweb: data free to use for non-commercial purposes, with citation. The data.gouv.fr record of the dataset states "License Not Specified". | <https://www.sentiweb.fr/france/fr/?page=database>; <https://www.data.gouv.fr/fr/datasets/estimation-dincidence-des-syndromes-grippaux> | Terms confirmed (non-commercial); no named licence |
| **SNS Portugal** Transparency portal, dataset `atendimentos-nos-csp-gripe` | No licence field found; site footer: "Todos os Direitos Reservados ao Governo da República Portuguesa". | <https://transparencia.sns.gov.pt/explore/dataset/atendimentos-nos-csp-gripe/information/> | Not confirmed |
| **Hong Kong CHP** (Centre for Health Protection) Flu Express | No terms on the CHP pages read. data.gov.hk terms (free commercial and non-commercial use with source identified) apply to data published on data.gov.hk. | <https://www.chp.gov.hk>; <https://data.gov.hk/en/terms-and-conditions> | Not confirmed for CHP pages |
| **JIHS Japan** (formerly NIID) sentinel surveillance (IDWR) | ID-Info usage rules: content may be used freely, including commercially, with source attribution (Government standard terms of use 1.0). | <https://id-info.jihs.go.jp/usage-contract.html> | Confirmed |
| Population estimates (age weighting in the pretraining-data build) | UN World Population Prospects 2024, single-age population, medium variant (`rerun_1011/database/build_population_weights.py`); terms not checked. | <https://population.un.org/wpp/> | Not checked |

## 2. Model inputs of the paper

Paths are relative to `experiments/`. Seasons run ISO week 36 to week 35; COVID-19 weeks
2020-W14 – 2022-W22 are masked. Feature list and availability lag per channel:
`configs/data/feature_availability.csv`.

| Input file (not distributed) | Content | Source and download | Build code (included) |
|---|---|---|---|
| `korea_six_models_20261123/inputs/kr_weekly_panel.csv` (3,059 rows, 2017-09-04 – 2026-01-12) | Korea, 7 age groups (<1, 1–6, 7–12, 13–18, 19–49, 50–64, 65+), 15 input channels. Columns: `date, ili, detection_rate, min_temp, max_temp, iso_year, iso_week, age_group, season, avg_temp, temp_range, week_sin, week_cos, days_since_peak, delta_ili, ili_lag1–3, avg_temp_lag1–2, detection_rate_lag1–2, observed, valid, covid_masked` | KDCA ILI: <https://dportal.kdca.go.kr/pot/is/st/influListAjax.do> (POST `icdNm=influ`); WHO FluNet Korea: <https://xmart-api-public.who.int/FLUMART/VIW_FNT?$format=csv>, detection rate = `100 × INF_ALL / SPEC_PROCESSED_NB`; KMA ASOS station 108 daily minimum/maximum temperature: <https://data.kma.go.kr> | `rerun_1011/src/kdca_ili_convert.py`; `rerun_1011/data/build_weekly_kdca.py` (`main(flunet_path, weather_daily, out_dir)`: weekly Mon–Sun aggregation, lags, phase features); `rerun_1011/src/data_prep.py` |
| `external_six_models_20261123/inputs/<TW|CH|UK|FR|PT>/kr_weekly_panel.csv` | External regions, 8 input channels (ILI and calendar/phase features; no weather or positivity) | Taiwan NIDSS <https://nidss.cdc.gov.tw/Cdcwnh/Cdcwnh02?disease=4>; Switzerland <https://www.idd.bag.admin.ch/api/v1/export/latest/INFLUENZA_sentinella/csv>; England: UKHSA annual and weekly data files (URLs in `external_multicountry_20261119/fetch_candidates.py`); France <https://www.sentiweb.fr/api/v1/datasets/rest/dataset?id=inc-3-PAY&span=all&$format=csv>; Portugal SNS export of `atendimentos-nos-csp-gripe` (URL in `external_country_candidates_20261122/fetch_official.py`) | downloads: `external_multicountry_20261119/fetch_candidates.py`, `external_country_candidates_20261122/fetch_official.py`, `emerging_timing_20261207/tools/fetch_taiwan_nidss.py`; CH/UK panels: `external_multicountry_20261119/prepare_candidates.py`. Folds, age groups and units per region: `inputs/<code>/manifest.json` (included) |
| `korea_six_models_20261123/inputs/pretrain_big.csv`, `pretrain_bignh.csv` (and copies in other experiments) | Multinational pretraining corpus: 69 surveillance systems, 30,173 eligible rows; Northern-Hemisphere subset of 40 series. Korea is never part of the corpus. | WHO FluID <https://xmart-api-public.who.int/FLUMART/VIW_FID_EPI>; ECDC ERVISS <https://github.com/EU-ECDC/Respiratory_viruses_weekly_data>; US CDC ILINet (10 HHS regions); Hong Kong CHP; JIHS Japan | `rerun_1011/src/build_corpus_big.py` (`1,000 × ILI_CASE / ILI_OUTPATIENTS`, ≥150 valid weeks, ≥3 seasons), `build_corpus_age.py`; `rerun_1011/database/build_europe_dataset.py`, `data_processing.py`. Cut-off dates per fold: `configs/folds/pretraining_cutoffs.csv` |

Each fold truncates the corpus at run time (`run_job.py::prepare`): before the first test origin in
the main runs, before the first validation origin in the strictly chronological runs. The external
experiment also blocks TW, CH, UK, FR, PT and AU (`external_six_models_20261123/controls.py`).

## 3. Archived releases (real-time replay)

| Data (not distributed) | Download | Code (included) | Record kept in the repository |
|---|---|---|---|
| KDCA weekly influenza bulletins, 44 issues from 2024-W24, with publication dates | <https://dportal.kdca.go.kr> | `kdca_replay_20261120/source/collect.py`, `parse_releases.py`, `replay.py` | URLs, publication dates and SHA-256 of each bulletin: `kdca_replay_20261120/release_manifest.json` |
| UKHSA weekly surveillance data files (138 `.ods`) | gov.uk content API, see `prof_feedback_20261210/exp3/collect_uk.py` | `exp3/collect_uk.py`, `parse_uk.py` | URL, publication date, retrieval time and SHA-256 of each file: `prof_feedback_20261210/exp3/uk_release_manifest.json` |
| WHO FluNet snapshots (4 archived exports) | Internet Archive copies of the FluNet export | `prof_feedback_20261210/round2/flunet/flunet_snapshots.py` | `round2/flunet/wayback_raw/SHA256SUMS` and metadata |

Archived releases are retrospective copies; they do not guarantee that a value was never revised
after first publication.

## 4. Data of supplementary analyses

| Analysis | Data (not distributed) | Download / build code (included) |
|---|---|---|
| Epidemic timing (Appendix A2) | KDCA all-age ILI (official all-age series), WHO FluNet subtypes, Taiwan NIDSS, KMA autumn weather | `emerging_timing_20261207/tools/fetch_taiwan_nidss.py`, `fetch_weather_autumn.py`, `build_panel.py` |
| Alert simulation, independent check | extended Korean and external panels | `forecast_2026_27_20261209/` |
| Data availability dates | KMA daily observations, KDCA panel at the time of collection | `availability_1111/run_20261111/` |

## 5. What is distributed

* Archived forecasts: for every forecast, the forecast value and the **observed value of the
  target week** (`y_true` and similar columns), because the errors are computed from them. These
  are single observed values per forecast target, not the input panels.
* Result tables (errors, scores, intervals) derived from them.
* Identifiers and metadata (keys of the evaluation points, fold definitions, release dates,
  hashes of withheld files).

## 6. Limitations of the provenance record

For older Hong Kong, Japan and US files the exact first download request and date could not be
recovered from local records; the build code and the SHA-256 in `EXCLUDED_DATA.csv` are the
available evidence. Definitions changed over time in some systems (France 2020 surveillance
change, Portugal coding/coverage, England report versions); see the protocol files of each
experiment.
