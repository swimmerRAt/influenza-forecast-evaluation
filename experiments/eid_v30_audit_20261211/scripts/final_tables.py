"""EID v30 audit: assemble fold_configuration.csv, pretraining_cutoff_audit.csv, feature_availability_audit.csv.
Date semantics (verified in rerun_1011/data/build_weekly_kdca.py, korea_six_models_20261123/source/{data_prep,dataset,protocol}.py and
by the perturbation tests in leakage_perturbation_tests_korea.csv):
  row date D = Monday. ILI row D = KDCA week Sunday D-1 .. Saturday D+5. Detection rate row D = FluNet ISO week Monday D .. Sunday D+6.
  Weather row D = daily ASOS-108 Monday D .. Sunday D+6 (weekly min of Tmin, max of Tmax).
  Origin t (row D_t): ILI/DR family use rows <= t-1; weather rows <= t (origin-week) or <= t-1 (completed-week); calendar = row t.
  Target h: ILI row t+h. Assumed issuance = Thursday D_t+3 (bulletin for week t-1 posted a median 5 days after Saturday D_t-2)."""
from pathlib import Path
import pandas as pd, numpy as np
H = Path(__file__).resolve().parents[1] / 'csv'
d = lambda x: x.strftime('%Y-%m-%d (%a)')
# ---------------- fold_configuration.csv
k = pd.read_csv(H / 'fold_configuration_detail_korea.csv'); k = k[k.weather.str.startswith('completed')]
e = pd.read_csv(H / 'fold_configuration_detail_external.csv')
rows = []
for _, r in k.iterrows():
    rows.append(dict(setting='Korea', fold=r.fold, training_period=f"seasons {r.train_seasons.replace('|', ', ')}; target rows {r.train_target_rows_start}..{r.train_target_rows_end}",
                     validation_period=f"season {r.val_season}: {r.val_target_rows_start}..{r.val_target_rows_end}",
                     calibration_period=f"season {r.cal_season}: {r.cal_target_rows_start}..{r.cal_target_rows_end}",
                     test_period=f"season {r.test_season}: {r.test_target_rows_start}..{r.test_target_rows_end}",
                     training_samples_windows=r.train_multi_horizon_windows, validation_samples_windows=r.val_multi_horizon_windows,
                     calibration_samples_windows=r.cal_multi_horizon_windows, test_samples_windows=r.test_multi_horizon_windows,
                     training_keys_per_horizon=r.train_per_horizon_keys, validation_keys_per_horizon=r.val_per_horizon_keys,
                     calibration_keys_per_horizon=r.cal_per_horizon_keys, test_keys_per_horizon=r.test_per_horizon_keys,
                     chronological=('NO: training includes 2021-22 rows after val/cal seasons' if r.fold in ('F2',) else
                                    'NO: training season 2021 after calibration season 2019' if r.fold == 'F3' else 'calibration precedes validation')))
for _, r in e.iterrows():
    rows.append(dict(setting=f'External {r.region}', fold=r.region, training_period=f"seasons {r.train_seasons.replace('|', ', ')}; target rows {r.train_target_rows_start}..{r.train_target_rows_end}",
                     validation_period=f"season {r.val_season}: {r.val_target_rows_start}..{r.val_target_rows_end}",
                     calibration_period=f"season {r.cal_season}: {r.cal_target_rows_start}..{r.cal_target_rows_end}",
                     test_period=f"seasons 2024, 2025: {r.test_target_rows_start}..{r.test_target_rows_end} (one model for both)",
                     training_samples_windows=r.train_multi_horizon_windows, validation_samples_windows=r.val_multi_horizon_windows,
                     calibration_samples_windows=r.cal_multi_horizon_windows, test_samples_windows=r.test_multi_horizon_windows,
                     training_keys_per_horizon=r.train_per_horizon_keys, validation_keys_per_horizon=r.val_per_horizon_keys,
                     calibration_keys_per_horizon=r.cal_per_horizon_keys, test_keys_per_horizon=r.test_per_horizon_keys,
                     chronological='yes (train < val 2022 < cal 2023 < test 2024-25)'))
F = pd.DataFrame(rows); F.to_csv(H / 'fold_configuration.csv', index=False)
print(F[['setting', 'training_samples_windows', 'validation_samples_windows', 'calibration_samples_windows', 'test_samples_windows', 'test_keys_per_horizon']].to_string(index=False))
print('Korea test keys', F[F.setting == 'Korea'].test_keys_per_horizon.sum(), 'External', F[F.setting != 'Korea'].test_keys_per_horizon.sum())
# ---------------- pretraining_cutoff_audit.csv
ck = pd.read_csv(H / 'pretraining_cutoff_audit_korea.csv'); ce = pd.read_csv(H / 'pretraining_cutoff_audit_external.csv')
lk = pd.read_csv(H / 'leakage_perturbation_tests_korea.csv'); le = pd.read_csv(H / 'leakage_perturbation_tests_external.csv')
ck['perturbation_after_cutoff_unchanged'] = ck.apply(lambda r: bool(lk[(lk.weather == r.weather) & (lk.fold == r.fold) & lk.test.str.startswith('overseas')].unchanged.all()), axis=1)
ck['perturbation_korean_test_values_unchanged'] = ck.apply(lambda r: bool(lk[(lk.weather == r.weather) & (lk.fold == r.fold) & lk.test.str.startswith('Korean raw')].unchanged.all()), axis=1)
ce['perturbation_target_test_values_unchanged'] = ce.region.map(le.set_index('region').unchanged)
pd.concat([ck, ce], ignore_index=True).to_csv(H / 'pretraining_cutoff_audit.csv', index=False)
# ---------------- feature_availability_audit.csv
cases = [('typical', '2023-10-16'), ('year-end (holiday bulletin delay period)', '2024-12-30'), ('ISO year boundary', '2026-01-05'),
         ('last Korean test origin', '2025-12-15'), ('2026-27 exploratory, first target 2026-08-31 (h=1)', '2026-08-24'),
         ('week 53 (ISO 2020-W53, inside COVID exclusion; not an evaluation origin)', '2020-12-28')]
out = []
for label, o in cases:
    D = pd.Timestamp(o)
    for wx, wlag in [('origin-week weather', 0), ('completed-week weather', 1)]:
        out.append(dict(case=label, weather_condition=wx, origin_row_monday=d(D), assumed_issuance_thursday=d(D + pd.Timedelta(days=3)),
                        iso_week=f"{D.isocalendar().year}-W{D.isocalendar().week:02d}",
                        ili_input_days=f"{d(D - pd.Timedelta(days=7*16+1))} .. {d(D - pd.Timedelta(days=2))}  (rows t-16..t-1, Sun-Sat; lag features to t-4, peak history 12 wk)",
                        detection_rate_input_days=f"{d(D - pd.Timedelta(days=7*16))} .. {d(D - pd.Timedelta(days=1))}  (rows t-16..t-1, ISO Mon-Sun)",
                        weather_input_days=(f"{d(D - pd.Timedelta(days=7*(15+wlag)))} .. {d(D + pd.Timedelta(days=6 - 7*wlag))}"),
                        weather_days_after_issuance=max(0, (D + pd.Timedelta(days=6 - 7 * wlag) - (D + pd.Timedelta(days=3))).days),
                        target_h1=f"{d(D + pd.Timedelta(days=6))} .. {d(D + pd.Timedelta(days=12))}",
                        target_h4=f"{d(D + pd.Timedelta(days=27))} .. {d(D + pd.Timedelta(days=33))}",
                        calendar_feature=f"week_sin/cos of ISO week of row t ({D.isocalendar().week}/52; week 53 -> 53/52 wraps to ~week 1)"))
A = pd.DataFrame(out); A.to_csv(H / 'feature_availability_audit.csv', index=False)
print(A[['case', 'weather_condition', 'origin_row_monday', 'weather_input_days', 'weather_days_after_issuance']].to_string(index=False))
