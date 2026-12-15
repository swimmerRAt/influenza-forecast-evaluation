# Files that some scripts need but that are not distributed

This list was produced by running every command of `REPRODUCIBILITY.md` in a clean environment installed from `requirements.txt`, recording each file a script opens, and noting the files that exist in the authors' project but not in this repository. Per-command input lists: `reproduce/command_inputs.csv`.

None of these files is needed by the scripts in `reproduce/` (`verify_paper_numbers.py`, `reproduce_table2.py`, `reproduce_korea_figure1.py`, `make_result_mapping.py`).

## 0. Raw surveillance and weather data (not redistributed)

No raw or processed input data are redistributed (see `DATA_LICENSES.md`). The scripts below open these files and stop without them; obtain the data from the providers and rebuild the files as described in `DATA_LICENSES.md`. The full list of withheld files, with sizes and SHA-256 of the copies used in the paper, is `EXCLUDED_DATA.csv`.

| Provider | Files opened by the commands | Used by |
|---|---|---|
| KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels) | `availability_1111/run_20261111/inputs/kr_weekly_panel.csv`, `emerging_timing_20261207/data/korea_ili_allage.csv`, `emerging_timing_20261207/raw/ili_allage_2005_2026.json`, `forecast_2026_27_20261209/data/kr_weekly_panel_ext.csv` and 3 more | `E/emerging_timing_20261207/tools/build_panel.py`, `E/emerging_timing_20261207/tools/step2_korea_timing.py`, `E/kdca_replay_20261120/source/parse_releases.py`, `E/korea_six_models_20261123/launch.py`, `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/persistence.py`, `E/l1_l2_full_corpus_20261202/verify.py`, `E/l4_requantification_20261203/run.py`, `E/l5_final_models_20261205/analyze.py`, `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py`, `E/matched_protocol_20261205/finalize.py`, `E/matched_protocol_20261205/l4.py`, `E/matched_protocol_20261205/phase_analysis.py`, `E/prof_feedback_20261210/exp3/score_korea.py`, `E/prof_feedback_20261210/exp5/alarm_sim.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/alarm/verify_exp5.py`, `E/prof_feedback_20261210/round2/analysis/lagw_full.py`, `E/prof_feedback_20261210/round2/baselines/baselines.py`, `E/prof_feedback_20261210/round2/gpu/setup.py`, `E/prof_feedback_20261210/round4/exp5/baselines_replay.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| KDCA weekly influenza bulletins (archived releases) | `kdca_replay_20261120/raw/2024w24.txt`, `kdca_replay_20261120/raw/2024w25.txt`, `kdca_replay_20261120/raw/2024w26.txt`, `kdca_replay_20261120/raw/2024w27.txt` and 41 more | `E/kdca_replay_20261120/source/parse_releases.py`, `E/prof_feedback_20261210/exp3/score_korea.py`, `E/prof_feedback_20261210/round4/exp5/baselines_replay.py` |
| KMA ASOS weather | `emerging_timing_20261207/data/seoul_asos108_aug_nov.csv` | `E/emerging_timing_20261207/tools/step2_korea_timing.py` |
| Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan) | `external_six_models_20261123/inputs/pretrain_big.csv`, `external_six_models_20261123/inputs/pretrain_bignh.csv`, `korea_six_models_20261123/inputs/pretrain_big.csv`, `korea_six_models_20261123/inputs/pretrain_bignh.csv` and 2 more | `E/external_six_models_20261123/launch.py`, `E/korea_six_models_20261123/launch.py`, `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/persistence.py`, `E/l1_l2_full_corpus_20261202/verify.py`, `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py`, `E/matched_protocol_20261205/finalize.py`, `E/prof_feedback_20261210/round2/gpu/setup.py`, `E/rerun_1011/src/build_corpus_big.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| Reseau Sentinelles (France) | `external_six_models_20261123/inputs/FR/kr_weekly_panel.csv` | `E/external_six_models_20261123/launch.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/baselines/baselines.py`, `E/prof_feedback_20261210/round2/gpu/setup.py` |
| SNS Portugal transparency portal | `external_six_models_20261123/inputs/PT/kr_weekly_panel.csv` | `E/external_six_models_20261123/launch.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/baselines/baselines.py`, `E/prof_feedback_20261210/round2/gpu/setup.py` |
| Swiss FOPH Sentinella | `external_six_models_20261123/inputs/CH/kr_weekly_panel.csv` | `E/external_six_models_20261123/launch.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/baselines/baselines.py`, `E/prof_feedback_20261210/round2/gpu/setup.py` |
| Taiwan CDC NIDSS | `emerging_timing_20261207/data/taiwan_ili_allage.csv`, `emerging_timing_20261207/raw/taiwan_nidss/age_history_charts.json`, `external_six_models_20261123/inputs/TW/kr_weekly_panel.csv` | `E/emerging_timing_20261207/tools/build_panel.py`, `E/emerging_timing_20261207/tools/step3_h3_lead_lag.py`, `E/external_six_models_20261123/launch.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/baselines/baselines.py`, `E/prof_feedback_20261210/round2/gpu/setup.py` |
| UKHSA | `external_six_models_20261123/inputs/UK/kr_weekly_panel.csv` | `E/external_six_models_20261123/launch.py`, `E/prof_feedback_20261210/exp3/score_uk.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/baselines/baselines.py`, `E/prof_feedback_20261210/round2/gpu/setup.py`, `E/prof_feedback_20261210/round4/exp5/baselines_replay.py` |
| UKHSA weekly surveillance report files (archived releases) | `prof_feedback_20261210/exp3/results/uk_vintages.csv`, `prof_feedback_20261210/exp3/uk_raw/Weekly-Influenza-and-COVID-19-surveillance-data-week-47.ods`, `prof_feedback_20261210/exp3/uk_raw/Weekly-flu-and-COVID-19-surveillance-data-w42-correction.ods`, `prof_feedback_20261210/exp3/uk_raw/Weekly-flu-and-COVID-19-surveillance-data-w43-correction.ods` and 135 more | `E/prof_feedback_20261210/exp3/parse_uk.py`, `E/prof_feedback_20261210/exp3/score_uk.py`, `E/prof_feedback_20261210/round4/exp5/baselines_replay.py` |
| US CDC ILINet | `rerun_1011/data/corpus_raw/cdc_ilinet_hhs.csv` | `E/rerun_1011/src/build_corpus_big.py` |
| WHO FluID | `rerun_1011/data/corpus_raw/who_fluid_epi.csv` | `E/rerun_1011/src/build_corpus_big.py` |
| WHO FluNet | `emerging_timing_20261207/data/flunet_positivity.csv`, `emerging_timing_20261207/raw/flunet_full.csv` | `E/emerging_timing_20261207/tools/build_panel.py`, `E/emerging_timing_20261207/tools/step2_korea_timing.py`, `E/emerging_timing_20261207/tools/step3_h3_lead_lag.py` |


## 1. Per-job outputs and weights (`jobs/` folders)

The trained weights and per-job outputs are not distributed (see `checkpoints/README.md`). The scripts below read these folders.

| Folder | Files read | Size | File types | Used by |
|---|---|---|---|---|
| `E/external_six_models_20261123/jobs/` | 655 | 42 MB | complete.json (480), predictions.csv (175) | `E/external_six_models_20261123/summarize.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/analysis/delay2.py`, `E/prof_feedback_20261210/round2/gpu/setup.py` |
| `E/korea_six_models_20261123/jobs/` | 786 | 87 MB | complete.json (384), evaluation_complete.json (175), model.pt (24), predictions.csv (175), source_split_audit.csv (4), validation.csv (24) | `E/eid_v30_audit_20261211/scripts/korea_latest12.py`, `E/korea_six_models_20261123/summarize.py`, `E/l4_requantification_20261203/run.py`, `E/l5_final_models_20261205/analyze.py`, `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py`, `E/matched_protocol_20261205/l4.py`, `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/prof_feedback_20261210/exp4/analyze.py`, `E/prof_feedback_20261210/round2/alarm/independent_eval.py`, `E/prof_feedback_20261210/round2/analysis/lagw_full.py`, `E/prof_feedback_20261210/round2/baselines/score.py`, `E/prof_feedback_20261210/round2/gpu/setup.py`, `E/selection_calibration_controls_20261203/analyze.py`, `E/weather_lag_20261209/compare.py` |
| `E/matched_protocol_20261205/arms/l2_p0/jobs/` | 20 | 7 MB | predictions.csv (20) | `E/prof_feedback_20261210/exp3/score_korea.py` |
| `E/matched_protocol_20261205/arms/nopeak/jobs/` | 20 | 6 MB | predictions.csv (20) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/weather_lag_20261209/compare.py` |
| `E/nopretrain_korea_only_20261206/jobs/` | 60 | 7 MB | complete.json (20), evaluation_complete.json (20), predictions.csv (20) | `E/nopretrain_korea_only_20261206/report.py`, `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/weather_lag_20261209/compare.py` |
| `E/prof_feedback_20261210/exp4/arms/korea_only/jobs/` | 40 | 13 MB | predictions.csv (40) | `E/prof_feedback_20261210/exp4/analyze.py` |
| `E/prof_feedback_20261210/exp4/arms/nopretrain_joint/jobs/` | 80 | 26 MB | predictions.csv (80) | `E/prof_feedback_20261210/exp4/analyze.py` |
| `E/prof_feedback_20261210/exp4/arms/pretrain/jobs/` | 160 | 52 MB | predictions.csv (160) | `E/prof_feedback_20261210/exp4/analyze.py` |
| `E/prof_feedback_20261210/round2/gpu/arms/d2_korea/jobs/` | 175 | 56 MB | predictions.csv (175) | `E/prof_feedback_20261210/round2/analysis/delay2.py` |
| `E/prof_feedback_20261210/round2/gpu/arms/ext_d1/jobs/` | 175 | 40 MB | predictions.csv (175) | `E/prof_feedback_20261210/round2/analysis/delay2.py` |
| `E/prof_feedback_20261210/round2/gpu/arms/ext_d2/jobs/` | 175 | 40 MB | predictions.csv (175) | `E/prof_feedback_20261210/round2/analysis/delay2.py` |
| `E/prof_feedback_20261210/round2/gpu/arms/lagw_korea_only/jobs/` | 48 | 13 MB | complete.json (8), predictions.csv (40) | `E/prof_feedback_20261210/round2/analysis/lagw_full.py` |
| `E/prof_feedback_20261210/round2/gpu/arms/lagw_pretrain/jobs/` | 432 | 78 MB | complete.json (192), predictions.csv (240) | `E/prof_feedback_20261210/round2/analysis/lagw_full.py` |
| `E/strict_chrono_20261213/jobs/` | 340 | 416 MB | model.pt (170), predictions.csv (170) | `E/strict_chrono_20261213/summarize.py` |
| `E/weather_lag_20261209/arms/korea_only_lag/jobs/` | 40 | 7 MB | complete.json (20), predictions.csv (20) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/prof_feedback_20261210/round2/analysis/lagw_full.py`, `E/prof_feedback_20261210/round2/gpu/setup.py`, `E/weather_lag_20261209/compare.py` |
| `E/weather_lag_20261209/arms/korea_only_nolag/jobs/` | 20 | 6 MB | predictions.csv (20) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/weather_lag_20261209/compare.py` |
| `E/weather_lag_20261209/arms/nopeak_lag/jobs/` | 20 | 6 MB | predictions.csv (20) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/prof_feedback_20261210/round2/analysis/lagw_full.py`, `E/weather_lag_20261209/compare.py` |
| `E/weather_lag_20261209/arms/nopeak_nolag/jobs/` | 20 | 6 MB | predictions.csv (20) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/weather_lag_20261209/compare.py` |
| `E/weather_lag_20261209/arms/reference_lag/jobs/` | 234 | 57 MB | complete.json (59), predictions.csv (175) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/prof_feedback_20261210/round2/analysis/delay2.py`, `E/prof_feedback_20261210/round2/analysis/lagw_full.py`, `E/prof_feedback_20261210/round2/gpu/setup.py`, `E/weather_lag_20261209/compare.py` |
| `E/weather_lag_20261209/arms/reference_nolag/jobs/` | 175 | 57 MB | predictions.csv (175) | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py`, `E/weather_lag_20261209/compare.py` |

Total: 3675 files, 1021 MB.

## 2. Archived development-stage predictions (`preds_*.csv`)

`E/rerun_1011/results/` held the prediction files of the development-stage experiments that the L1–L4 evaluation-bias analyses re-score. They are not distributed. Without them the scripts below stop; their archived outputs (CSV files in each experiment folder) are included. No number in the submitted manuscript depends on these files: the Table 2 and Appendix A3 values are recomputed by `reproduce/reproduce_table2.py` from the archived forecasts of the matched-protocol, calibration-control and L5 experiments that are included.

91 files, 388 MB in total:

| File | Size | Used by |
|---|---|---|
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_colagnn.csv` | 3.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_A_mse_s0.csv` | 1.7 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_A_mse_s1.csv` | 1.8 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_A_mse_s2.csv` | 1.8 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_A_mse_s3.csv` | 1.8 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_A_mse_s4.csv` | 1.8 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball75_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball75_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball75_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball75_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball75_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball90_s0.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball90_s1.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball90_s2.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball90_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_C_pinball90_s4.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L0.4_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L0.4_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L0.4_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L0.4_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L0.4_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L2_s0.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L2_s1.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L2_s2.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L2_s3.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mae_L2_s4.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L0.4_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L0.4_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L0.4_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L0.4_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L0.4_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L2_s0.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L2_s1.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L2_s2.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L2_s3.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_asym_mse_L2_s4.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L0.4_s0.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L0.4_s1.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L0.4_s2.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L0.4_s3.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L0.4_s4.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L2_s0.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L2_s1.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L2_s2.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L2_s3.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_focal_L2_s4.csv` | 1.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L0.4_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L0.4_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L0.4_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L0.4_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L0.4_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L2_s0.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L2_s1.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L2_s2.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L2_s3.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_proposed_L2_s4.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L0.4_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L0.4_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L0.4_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L0.4_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L0.4_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L2_s0.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L2_s1.csv` | 2.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L2_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L2_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_lag1105_patch_weight_hi_L2_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A1_lag1105_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A1_lag1105_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A1_lag1105_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A1_lag1105_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A1_lag1105_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A3_lag1105_s0.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A3_lag1105_s1.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A3_lag1105_s2.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A3_lag1105_s3.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P0_hindcast_s2_cj_A3_lag1105_s4.csv` | 2.1 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_colagnn.csv` | 3.2 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A1.csv` | 5.3 MB | `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A1_hb.csv` | 12.5 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py`, `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A1_hb34.csv` | 8.4 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py`, `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A1_s34a.csv` | 3.5 MB | `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A2_hb.csv` | 12.5 MB | `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A2_hb34.csv` | 8.4 MB | `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A3.csv` | 5.3 MB | `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A3_hb.csv` | 12.5 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py`, `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A3_hb34.csv` | 8.4 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py`, `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A3_s34a.csv` | 3.5 MB | `E/l3_selection_20261202/five_seed.py`, `E/l3_selection_20261202/verify_results.py`, `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A4_hb.csv` | 12.5 MB | `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s2_cj_A4_hb34.csv` | 8.4 MB | `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_s34_patchtst_vanilla_p1b.csv` | 52.0 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |
| `E/rerun_1011/results/preds_losszoo_P1b_realtime_tst.csv` | 77.9 MB | `E/l1_l2_full_corpus_20261202/neural.py`, `E/l1_l2_full_corpus_20261202/verify.py` |

## 3. Other files

| File | Size | Used by | Note |
|---|---|---|---|
| `E/l3_selection_20261202/models/GBM-AT/F2_c2.pkl` | 3.5 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-AT/F3_c2.pkl` | 7.5 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-AT/F4_c2.pkl` | 9.5 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-AT/F5_c2.pkl` | 12.2 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-tuned/F2_c2.pkl` | 3.5 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-tuned/F3_c0.pkl` | 1.7 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-tuned/F4_c0.pkl` | 2.1 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/GBM-tuned/F5_c2.pkl` | 11.8 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Persistence/F2_c0.pkl` | 0.1 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Persistence/F3_c0.pkl` | 0.1 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Persistence/F4_c0.pkl` | 0.1 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Persistence/F5_c0.pkl` | 0.1 MB | `E/l5_multimodel_20261203/analyze.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Ridge-AT/F2_c3.pkl` | 0.1 MB | `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Ridge-AT/F3_c3.pkl` | 0.2 MB | `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Ridge-AT/F4_c3.pkl` | 0.2 MB | `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py` | fitted L3 benchmark model (pickle) |
| `E/l3_selection_20261202/models/Ridge-AT/F5_c3.pkl` | 0.2 MB | `E/l5_multimodel_20261203/analyze.py`, `E/l5_requantification_20261203/run.py` | fitted L3 benchmark model (pickle) |
| `E/matched_protocol_20261205/l4/RESULTS_KO.md` | 0.001 MB | `E/matched_protocol_20261205/finalize.py` | internal note read by the script; not distributed |
| `E/rerun_1011/results/final_alarm_perfold_1102.csv` | 0.001 MB | `E/l4_requantification_20261203/run.py`, `E/selection_calibration_controls_20261203/analyze.py` | archived development-stage result |
| `E/rerun_1011/results/lag_p0_1105/summary.csv` | 0.001 MB | `E/l1_l2_full_corpus_20261202/neural.py` | archived development-stage result |

## 4. Scripts that need a GPU or arguments

* `E/rerun_1011/data/build_weekly_kdca.py`: build script with a `main(flunet_path, weather_daily, out_dir)` entry point; call it from Python with the raw-download paths (raw data are not redistributed; see `DATA_LICENSES.md`).
* `E/korea_six_models_20261123/source/dataset.py`: imported by `train.py`/`run_job.py`; not meant to be run directly.
* `E/l3_selection_20261202/run.py`: `run.py --initialize | --worker MODEL | --summarize`; `--worker` trains on GPU.
* `E/selection_calibration_controls_20261203/replay_calibration.py`: inference with locked weights; asserts `torch.cuda.is_available()`; needs the trained weights (not distributed).
* `E/kdca_replay_20261120/source/replay.py`: asserts a GPU to match the archived FP32 execution; needs the trained weights (not distributed).
* `E/korea_six_models_20261123/launch.py --slots 0,1`: queries `nvidia-smi` and starts `run_job.py` jobs.
* `E/prof_feedback_20261210/round2/gpu/launch.py 0,1`: starts `worker.py` jobs.
* `E/external_six_models_20261123/launch.py --slots 0,1`: queries `nvidia-smi` and starts `run_job.py` jobs.
* `E/strict_chrono_20261213/launch.py --slots 0,1`: queries `nvidia-smi` and starts `engine.py` jobs.
