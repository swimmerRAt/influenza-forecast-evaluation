# Reproducing the paper

All paths below are relative to the repository root. `E/` stands for `experiments/`.
"CPU" = runs from the files of this repository and its release asset (`README.md`).
"Input data" = also needs surveillance/weather input files, which are not redistributed; rebuild
them as described in `DATA_LICENSES.md`. "Weights" = also needs per-job predictions and
checkpoints, which are not distributed. "GPU" = full re-training (also needs input data).

Numbers are re-computed from archived predictions by:

```bash
python reproduce/verify_paper_numbers.py      # 247 numbers of the submitted manuscript, CPU, ~1 min
python reproduce/reproduce_table2.py          # Table 2 / Appendix A3 (L1-L5) values and intervals, CPU
python reproduce/reproduce_korea_figure1.py   # re-runs the Table 3 (Korea) / Figure 1 analysis and bootstrap, CPU
python reproduce/make_result_mapping.py       # PAPER_RESULT_MAPPING.csv from the outputs above
```

They write CSV files to `results/verification/` and logs to `results/verification/logs/`; none of
them needs input data or weights.

## 1. Paper item → code → output

| Paper item | Experiment | Script(s) | Output file(s) | Needs |
|---|---|---|---|---|
| **Table 1** – input channels (Korea 15, external 8) | data build | `E/rerun_1011/data/build_weekly_kdca.py`, `E/korea_six_models_20261123/source/{protocol,dataset}.py` | `E/korea_six_models_20261123/inputs/kr_weekly_panel.csv` (not distributed); `configs/data/feature_availability.csv` | input data |
| **Table 2** – L1 input leakage, L2 reporting delay | `E/l1_l2_full_corpus_20261202/`; L2 neural table `E/matched_protocol_20261205/arms/l2_p0` | `neural.py`, `persistence.py`, `verify.py`; CIs `E/prof_feedback_20261210/round2/l1l2_ci/` | `E/l1_l2_full_corpus_20261202/*.csv`, `E/matched_protocol_20261205/summary/` CPU (`reproduce/reproduce_table2.py`, `l1l2_ci.py`) / input data (`persistence.py`) / predictions not distributed (`neural.py`, `verify.py`; see `MISSING_DEPENDENCIES.md`) / GPU |
| **Table 2** – L3 model selection | `E/l3_selection_20261202/`, `E/selection_calibration_controls_20261203/` | `run.py`, `five_seed.py`, `verify_results.py` | `E/l3_selection_20261202/paired_predictions.csv`, `models/*/test_predictions.csv` | CPU (`reproduce/reproduce_table2.py`, from `E/matched_protocol_20261205/summary/` and `E/l5_final_models_20261205/paired_predictions.csv`) / predictions not distributed (`MISSING_DEPENDENCIES.md`) / GPU (`run.py --worker`) |
| **Table 2** – L4 calibration | `E/l4_requantification_20261203/`, `E/matched_protocol_20261205/l4/` | `run.py`, `E/matched_protocol_20261205/l4.py` | csv files in those folders | CPU (`reproduce/reproduce_table2.py`, from the archived calibration and test forecasts) / weights, input data and predictions not distributed (`MISSING_DEPENDENCIES.md`) |
| **Table 2** – L5 evaluation set | `E/l5_requantification_20261203/`, `E/l5_multimodel_20261203/`, `E/l5_final_models_20261205/` | `run.py`, `analyze.py` | `counts.csv`, `excluded_points.csv`, result csv | CPU (`reproduce/reproduce_table2.py`) / weights |
| **Table 3** – Korea, 12 methods (completed-week weather) | neural: `E/prof_feedback_20261210/round2/gpu/arms/lagw_pretrain`; baselines: `E/prof_feedback_20261210/round2/baselines/` | train `round2/gpu/launch.py`; ensemble `round2/analysis/lagw_full.py`; baselines `round2/baselines/baselines.py`; table + CIs `E/eid_v30_audit_20261211/scripts/korea_latest12.py` | `round2/analysis/results/lagw_predictions_<model>.csv.gz`, `round2/baselines/results/baseline_points.csv.gz` → `results/tables/table3_korea_*.csv` | CPU (`reproduce/reproduce_korea_figure1.py`) / input data (`baselines.py`) / weights (`lagw_full.py`, `score.py`, origin-week side column) / GPU |
| **Table 3** – 5 external regions | `E/external_six_models_20261123/` + baselines above + `E/prof_feedback_20261210/round3/ext_baselines/` | `launch.py`, `run_job.py`, `summarize.py`; table `E/eid_v30_audit_20261211/scripts/external_latest12.py` | `summary/test_predictions.csv` → `results/tables/table3_external_*.csv` | CPU (`external_latest12.py`) / weights (`summarize.py`) / GPU |
| **Table 4** – strictly chronological refitting (PP-Former 0.5240) | `E/strict_chrono_20261213/` | `launch.py --slots 0,1` → `engine.py`; `summarize.py` | `summary/all_test_points.csv.gz`, `summary/table_A9_13.csv`, `summary/paired_contrasts.csv` → `results/tables/table4_strict_*` | CPU (scores) / weights (`summarize.py`) / GPU |
| **Table 4** and Results – archived-release replay, matched completed-week weather (0.8300 → 1.0077; conditions B_wlag, D_dr_wlag) | KDCA bulletins `E/kdca_replay_20261120/`; scoring `E/prof_feedback_20261210/round4/exp5/`; England `E/prof_feedback_20261210/exp3/` | `kdca_replay_20261120/source/{collect,parse_releases,replay}.py`; `round4/exp5/{replay_korea_r4,baselines_replay,score_exp5}.py`; `exp3/{collect_uk,parse_uk,replay_uk,score_uk}.py` | `round4/exp5/results/korea_scores.csv`, `korea_contrasts.csv`, `england_*.csv` → `results/tables/table4_archived_replay_*` | CPU (scores) / input data (bulletin parsing, baselines) / weights (re-inference) |
| Results – original origin-week weather replay (0.834 → 1.012; C_same 0.925) and England (D − B 0.043) | `E/prof_feedback_20261210/exp3/` | `replay_korea.py`, `score_korea.py`, `score_pp_vs_others.py`; England `collect_uk.py`, `parse_uk.py`, `replay_uk.py`, `score_uk.py` | `exp3/results/korea_arm_scores.csv`, `korea_contrasts.csv`, `uk_arm_scores.csv`, `uk_contrasts.csv` | CPU (scores) / input data (England parsing and scoring) / weights (Korean re-inference) |
| **Figure 1A** – high-activity forecasting (536 points) | as Table 3 | `E/eid_v30_audit_20261211/scripts/korea_latest12.py`; mean signed error (training-q90/q50 subsets) `E/prof_feedback_20261210/round3/magnitude/magnitude.py` | `results/figures/figure1a_high_activity_results.csv`, `results/tables/table3_korea_smae_by_subset.csv`; drawing code not included (`results/figures/README.md`) | CPU (`reproduce/reproduce_korea_figure1.py`) |
| **Figure 1B** – peak error by lead time (28 peaks) | as Table 3 | `korea_latest12.py` (28 peaks; bootstrap seed 20261211) → `E/eid_v30_audit_20261211/scripts/figure_1b.py` | `results/figures/figure1b_peak_*.csv`, `figure1b.png/.pdf` | CPU (`reproduce/reproduce_korea_figure1.py`) |
| **Figure 2** – archived ILI release availability: Korea C and C_same vs. B, England D and D_same vs. B (all origins and October–May) | `E/prof_feedback_20261210/exp3/` | `score_korea.py`, `score_uk.py` | `exp3/results/korea_contrasts.csv`, `korea_contrasts_pp_vs_others.csv`, `uk_contrasts.csv`; drawing code not included (`results/figures/README.md`) | CPU (scores from archived files) |
| Results – fixed 2-week reporting delay (Appendix Table A9-4) | `E/prof_feedback_20261210/round2/analysis/` | `delay2.py` | `round2/analysis/results/delay2_*.csv` | weights |
| **Appendix A2** – epidemic timing | `E/emerging_timing_20261207/` | `tools/build_panel.py`, `tools/step2_korea_timing.py`, `tools/step3_h3_lead_lag.py` | `results/step2_*`, `results/step3_*` | input data |
| **Appendix A5** – model architecture | — | `models/pp_former.py` → `E/korea_six_models_20261123/source/models.py`, `source/train.py::build_model` | `configs/hyperparameters/` | — |
| **Appendix A6** – multinational pretraining | `E/nopretrain_korea_only_20261206/`, `E/prof_feedback_20261210/exp4/`, `E/matched_protocol_20261205/arms/nopretrain` | `run.py`, `report.py`; `exp4/{setup,launch,analyze}.py` | `phase_scores.csv`, `paired_block_intervals.csv`, `exp4/results/` | weights / GPU |
| **Ablation study** (peak-preserving pooling, anchoring, multiscale embedding, pretraining) | `E/matched_protocol_20261205/arms/{reference,nopeak,noanchor,singlescale,nopretrain,level,random}`; phase CIs `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py` | `run.py`, `worker.py`, `finalize.py`, `phase_analysis.py` | `E/matched_protocol_20261205/summary/ablation_predictions.csv`, `exp1_2/results/` | input data (`phase_analysis.py`) / weights (`exp1_phase_ci.py`) / GPU; `finalize.py` also reads an internal note that is not distributed |
| **Appendix A8** – alert simulation, supplementary forecasts | `E/prof_feedback_20261210/exp5/`, `E/prof_feedback_20261210/round2/alarm/` | `exp5/alarm_sim.py`, `round2/alarm/{verify_exp5,external_ci,independent_eval}.py` | `exp5/results/`, `round2/alarm/results/` | CPU (`external_ci.py`) / input data (`alarm_sim.py`, `verify_exp5.py`) / weights (`independent_eval.py`) |
| **Appendix A9** – robustness, bootstrap variants, origin-overlap sensitivity | `E/eid_v30_audit_20261211/`, `E/eid_v31_final_audit_20261211/` | `scripts/collect_bootstrap.py`, `scripts/origin_overlap_sensitivity.py` | `results/tables/bootstrap_results_index.csv`, `origin_overlap_sensitivity.csv` | CPU |
| Multinational corpus (69 systems, 30,173 eligible rows) | `E/rerun_1011/src/build_corpus_big.py`, `E/europe_pretraining_quality_20261122/`, `E/external_country_candidates_20261122/` | as named | `E/korea_six_models_20261123/inputs/pretrain_big.csv`, `pretrain_bignh.csv` (not distributed) | input data |

> Table, figure and appendix numbers follow the submitted manuscript (v53). If the numbering
> changes in a later version, update the first column only; the code paths do not change.

## 2. Evaluation definitions (code locations)

| Definition | Code |
|---|---|
| sMAE and macro average (season → age × horizon cell) | `E/prof_feedback_20261210/bootlib.py::macro` (`evaluation/metrics.py`) |
| Paired moving / circular block bootstrap over forecast origins, 2,000 reps, 4- and 8-week blocks | `bootlib.py::boot` (`evaluation/bootstrap.py`) |
| Calibration multipliers (estimated on the calibration season, horizon-specific) | `E/korea_six_models_20261123/summarize.py`, `E/strict_chrono_20261213/summarize.py`; table `results/tables/table4_strict_chronological_calibration_multipliers.csv` |
| Fixed test keys (Korea 4,690; strict-chronological common keys 4,480) | `E/korea_six_models_20261123/summary/fixed_test_keys.csv`, `E/strict_chrono_20261213/summary/common_test_keys.csv` |
| Folds (train → validation → calibration → test) | `E/korea_six_models_20261123/source/splits.py`; `configs/folds/` |
| Reporting delay / information-availability rule | `E/korea_six_models_20261123/source/protocol.py`, `run_job.py::prepare`; lag maps in `E/prof_feedback_20261210/round2/gpu/worker.py` |
| Pretraining cutoff and leakage controls | `E/korea_six_models_20261123/run_job.py::prepare`, `source/source_windows.py::clean_windows`, `E/external_six_models_20261123/controls.py` |
| Ensemble selection (locked before test scoring) | `summarize.py` of each experiment; locked files in `configs/ensembles/` |

## 3. Re-training from scratch (GPU)

```bash
# Korea, origin-week reference runs (Table 3 side column, replay, ablations)
cd experiments/korea_six_models_20261123 && python launch.py --slots 0,1 && python summarize.py
# Korea, completed-week weather runs (Table 3)
cd experiments/prof_feedback_20261210/round2/gpu && python setup.py && python launch.py 0,1
cd ../analysis && python lagw_full.py
# External regions (Table 3)
cd experiments/external_six_models_20261123 && python launch.py --slots 0,1 && python summarize.py
# Strictly chronological refitting (Table 4)
cd experiments/strict_chrono_20261213 && python launch.py --slots 0,1 && python summarize.py
# Statistical baselines (Korea + 5 regions)
cd experiments/prof_feedback_20261210/round2/baselines && python baselines.py && python score.py
```

Notes
* Re-training needs the input data (`DATA_LICENSES.md`) placed at the paths listed in
  `EXCLUDED_DATA.csv`.
* Launchers call `python` from `PATH` (shell scripts: `$PY`, default `python`). The original
  server's interpreter path was removed from the code; experiment records show it as
  `<venv>/bin/python` and the project directory as `<project_root>`.
* Original runs did not force deterministic cuDNN; re-trained members differ slightly from the
  archived ones (non-deterministic cuDNN backward kernels). `strict_chrono_20261213` used
  `cudnn.deterministic=True`. Archived predictions are the reference for the reported numbers.
* Per-job outputs are written to `jobs/<model>_<fold>_<candidate>_s<seed>/`.

## 4. Commands tested in a clean environment

Every command above was run on 2026-12-15 in a new Python 3.12.3 virtual environment created from
`requirements.txt` (CPU-only PyTorch 2.10.0, no GPU), each in a fresh copy of this repository.
File access was recorded; subprocesses and network access were blocked. The input files that each
command actually opened are listed in `reproduce/command_inputs.csv`; the files that are not
distributed (input data, weights, development-stage predictions) are listed in
`MISSING_DEPENDENCIES.md`. Of the 59 commands, 12 run from the distributed files; 13 stop only
because input data are not redistributed; the others need weights, development-stage predictions,
a GPU or arguments (several of them also need input data).

Note that the experiment scripts write their outputs into their own folders and overwrite the
archived copies. Run them on a copy of the repository if the archived files are to be kept.
The scripts in `reproduce/` do not overwrite archived files.

| Paper item | Command (run inside the script's folder) | Result in a clean environment | What it needs |
|---|---|---|---|
| Table 1 | `E/rerun_1011/data/build_weekly_kdca.py` | needs arguments | build script with a `main(flunet_path, weather_daily, out_dir)` entry point; call it from Python with the raw-download paths (raw data are not redistributed; see `DATA_LICENSES.md`) |
| Table 1 | `E/korea_six_models_20261123/source/protocol.py` | runs | 1 input file, all in the repository |
| Table 1 | `E/korea_six_models_20261123/source/dataset.py` | module | imported by `train.py`/`run_job.py`; not meant to be run directly |
| Table 2 L1/L2 | `E/l1_l2_full_corpus_20261202/persistence.py` | stops: raw data not redistributed | raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)) |
| Table 2 L1/L2 | `E/l1_l2_full_corpus_20261202/neural.py` | stops: input not distributed | not distributed: raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)); `rerun_1011/results/preds_losszoo_*.csv`; `rerun_1011/results/lag_p0_1105/summary.csv` |
| Table 2 L1/L2 | `E/l1_l2_full_corpus_20261202/verify.py` | stops: input not distributed | not distributed: raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)); `rerun_1011/results/preds_losszoo_*.csv` |
| Table 2 L1/L2 | `E/prof_feedback_20261210/round2/l1l2_ci/l1l2_ci.py` | runs | 4 input files, all in the repository |
| Table 2 L3 | `E/l3_selection_20261202/run.py` | needs arguments | `run.py --initialize | --worker MODEL | --summarize`; `--worker` trains on GPU |
| Table 2 L3 | `E/l3_selection_20261202/five_seed.py` | stops: input not distributed | not distributed: `rerun_1011/results/preds_losszoo_*.csv` |
| Table 2 L3 | `E/l3_selection_20261202/verify_results.py` | stops: input not distributed | not distributed: `rerun_1011/results/preds_losszoo_*.csv` |
| Table 2 L3 | `E/selection_calibration_controls_20261203/analyze.py` | stops: input not distributed | not distributed: raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)); per-job files under `jobs/` (not distributed); `rerun_1011/results/preds_losszoo_*.csv`; `rerun_1011/results/final_alarm_perfold_1102.csv` |
| Table 2 L3 | `E/selection_calibration_controls_20261203/replay_calibration.py` | stops: GPU required | inference with locked weights; asserts `torch.cuda.is_available()`; needs the trained weights (not distributed) |
| Table 2 L4 | `E/l4_requantification_20261203/run.py` | stops: input not distributed | not distributed: raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)); per-job files under `jobs/` (not distributed); `rerun_1011/results/preds_losszoo_*.csv`; `rerun_1011/results/final_alarm_perfold_1102.csv` |
| Table 2 L4 | `E/matched_protocol_20261205/l4.py` | stops: input not distributed | not distributed: raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)); per-job files under `jobs/` (not distributed) |
| Table 2 L5 | `E/l5_requantification_20261203/run.py` | stops: input not distributed | not distributed: raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)); per-job files under `jobs/` (not distributed); `l3_selection_20261202/models/*/*.pkl` |
| Table 2 L5 | `E/l5_multimodel_20261203/analyze.py` | stops: input not distributed | not distributed: raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)); per-job files under `jobs/` (not distributed); `l3_selection_20261202/models/*/*.pkl` |
| Table 2 L5 | `E/l5_final_models_20261205/analyze.py` | stops: input not distributed | not distributed: raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)); per-job files under `jobs/` (not distributed) |
| Table 3 Korea | `E/prof_feedback_20261210/round2/analysis/lagw_full.py` | stops: input not distributed | not distributed: raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)); per-job files under `jobs/` (not distributed) |
| Table 3 Korea | `E/prof_feedback_20261210/round2/baselines/baselines.py` | stops: raw data not redistributed | raw data, not redistributed (6 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Reseau Sentinelles (France); SNS Portugal transparency portal; Swiss FOPH Sentinella; Taiwan CDC NIDSS; UKHSA) |
| Table 3 Korea | `E/prof_feedback_20261210/round2/baselines/score.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Table 3 Korea / Fig 1A / Fig 1B | `E/eid_v30_audit_20261211/scripts/korea_latest12.py` | stops: input not distributed | only its origin-week side column needs per-job files under `jobs/` (not distributed); `reproduce/reproduce_korea_figure1.py` runs everything else unchanged |
| Figure 1B | `E/eid_v30_audit_20261211/scripts/figure_1b.py` | runs | 2 input files, all in the repository |
| Table 3 external | `E/eid_v30_audit_20261211/scripts/external_latest12.py` | runs | 3 input files, all in the repository |
| Table 3 external | `E/external_six_models_20261123/summarize.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Table 4 strict | `E/strict_chrono_20261213/summarize.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Table 4 replay | `E/kdca_replay_20261120/source/parse_releases.py` | stops: raw data not redistributed | raw data, not redistributed (45 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); KDCA weekly influenza bulletins (archived releases)) |
| Table 4 replay | `E/kdca_replay_20261120/source/replay.py` | stops: GPU required | asserts a GPU to match the archived FP32 execution; needs the trained weights (not distributed) |
| Table 4 replay | `E/prof_feedback_20261210/round4/exp5/replay_korea_r4.py` | runs | 17 input files, all in the repository |
| Table 4 replay | `E/prof_feedback_20261210/round4/exp5/baselines_replay.py` | stops: raw data not redistributed | raw data, not redistributed (4 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); KDCA weekly influenza bulletins (archived releases); UKHSA; UKHSA weekly surveillance report files (archived releases)) |
| Table 4 replay / Fig 2 | `E/prof_feedback_20261210/round4/exp5/score_exp5.py` | runs | 7 input files, all in the repository |
| Table 4 replay England | `E/prof_feedback_20261210/exp3/parse_uk.py` | stops: raw data not redistributed | raw data, not redistributed (138 files: UKHSA weekly surveillance report files (archived releases)) |
| Table 4 replay England | `E/prof_feedback_20261210/exp3/replay_uk.py` | runs | 17 input files, all in the repository |
| Table 4 replay England | `E/prof_feedback_20261210/exp3/score_uk.py` | stops: raw data not redistributed | raw data, not redistributed (2 files: UKHSA; UKHSA weekly surveillance report files (archived releases)) |
| Results replay (origin-week) | `E/prof_feedback_20261210/exp3/score_korea.py` | stops: input not distributed | not distributed: raw data, not redistributed (2 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); KDCA weekly influenza bulletins (archived releases)); per-job files under `jobs/` (not distributed) |
| Figure 1A | `E/prof_feedback_20261210/round3/magnitude/magnitude.py` | runs | 14 input files, all in the repository |
| Figure 2 | `E/prof_feedback_20261210/round2/analysis/delay2.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Figure 2 | `E/weather_lag_20261209/compare.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Appendix A2 | `E/emerging_timing_20261207/tools/build_panel.py` | stops: raw data not redistributed | raw data, not redistributed (4 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Taiwan CDC NIDSS; WHO FluNet) |
| Appendix A2 | `E/emerging_timing_20261207/tools/step2_korea_timing.py` | stops: raw data not redistributed | raw data, not redistributed (3 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); KMA ASOS weather; WHO FluNet) |
| Appendix A2 | `E/emerging_timing_20261207/tools/step3_h3_lead_lag.py` | stops: raw data not redistributed | raw data, not redistributed (2 files: Taiwan CDC NIDSS; WHO FluNet) |
| Appendix A6 | `E/nopretrain_korea_only_20261206/report.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Appendix A6 | `E/prof_feedback_20261210/exp4/analyze.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Ablation | `E/matched_protocol_20261205/finalize.py` | stops: input not distributed | not distributed: raw data, not redistributed (3 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)); `matched_protocol_20261205/l4/RESULTS_KO.md` |
| Ablation | `E/matched_protocol_20261205/phase_analysis.py` | stops: raw data not redistributed | raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)) |
| Ablation | `E/prof_feedback_20261210/exp1_2/exp1_phase_ci.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| Appendix A8 | `E/prof_feedback_20261210/exp5/alarm_sim.py` | stops: raw data not redistributed | raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)) |
| Appendix A8 | `E/prof_feedback_20261210/round2/alarm/verify_exp5.py` | stops: raw data not redistributed | raw data, not redistributed (1 file: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels)) |
| Appendix A8 | `E/prof_feedback_20261210/round2/alarm/external_ci.py` | runs | 2 input files, all in the repository |
| Appendix A8 | `E/prof_feedback_20261210/round2/alarm/independent_eval.py` | stops: input not distributed | not distributed: raw data, not redistributed (6 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Reseau Sentinelles (France); SNS Portugal transparency portal; Swiss FOPH Sentinella; Taiwan CDC NIDSS; UKHSA); per-job files under `jobs/` (not distributed) |
| Appendix A9 | `E/eid_v30_audit_20261211/scripts/collect_bootstrap.py` | runs | 29 input files, all in the repository |
| Appendix A9 | `E/eid_v31_final_audit_20261211/scripts/origin_overlap_sensitivity.py` | runs | 17 input files, all in the repository |
| Corpus | `E/rerun_1011/src/build_corpus_big.py` | stops: raw data not redistributed | raw data, not redistributed (3 files: Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan); US CDC ILINet; WHO FluID) |
| GPU sec3 | `E/korea_six_models_20261123/launch.py --slots 0,1` | not run (starts GPU jobs) | queries `nvidia-smi` and starts `run_job.py` jobs; also needs raw data, not redistributed (3 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan)) |
| GPU sec3 | `E/korea_six_models_20261123/summarize.py` | stops: input not distributed | not distributed: per-job files under `jobs/` (not distributed) |
| GPU sec3 | `E/prof_feedback_20261210/round2/gpu/setup.py` | stops: input not distributed | not distributed: raw data, not redistributed (10 files: KDCA ILI (with WHO FluNet positivity and KMA weather in the model panels); Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan); Reseau Sentinelles (France); SNS Portugal transparency portal; Swiss FOPH Sentinella; Taiwan CDC NIDSS; UKHSA); per-job files under `jobs/` (not distributed) |
| GPU sec3 | `E/prof_feedback_20261210/round2/gpu/launch.py 0,1` | not run (starts GPU jobs) | starts `worker.py` jobs |
| GPU sec3 | `E/external_six_models_20261123/launch.py --slots 0,1` | not run (starts GPU jobs) | queries `nvidia-smi` and starts `run_job.py` jobs; also needs raw data, not redistributed (7 files: Multinational pretraining corpus (WHO FluID, ERVISS, US CDC, Hong Kong, Japan); Reseau Sentinelles (France); SNS Portugal transparency portal; Swiss FOPH Sentinella; Taiwan CDC NIDSS; UKHSA) |
| GPU sec3 | `E/strict_chrono_20261213/launch.py --slots 0,1` | not run (starts GPU jobs) | queries `nvidia-smi` and starts `engine.py` jobs |
| README | `E/korea_six_models_20261123/run_job.py --help` | runs | 3 input files, all in the repository |

## 5. Integrity

* `MANIFEST.sha256` lists the SHA-256 of every file in this repository:
  `sha256sum -c MANIFEST.sha256`.
* Experiment-level `manifest.json` files record the hashes of each experiment's protocol
  documents, code and outputs as they are in this repository. Files that are not distributed
  (input data, weights, per-job outputs, logs, internal notes) show as missing if those manifests
  are checked. Seven recorded hashes that differ from the distributed file are explained in
  `docs/HASH_MISMATCHES.md`.
