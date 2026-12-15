# experiments/

Experiment folders of the runs reported in the paper (weights, per-job folders, logs, caches and
internal notes are not included). Folder names keep their run
dates because the scripts refer to each other by these names. Many protocol and report files
are in Korean; the run code, configuration and result files are language-neutral.
`MANIFEST.sha256` at the repository root lists the SHA-256 of every file.

| Folder | Role in the paper |
|---|---|
| `korea_six_models_20261123/` | Main Korean engine: data protocol, PP-Former source (`source/models.py`, `source/train.py`), official baselines (`adapters.py`, `vendor/`), candidate plan, origin-week reference runs, fixed test keys |
| `external_six_models_20261123/` | Five external regions (TW, CH, UK, FR, PT): inputs, leakage controls, locked ensembles, predictions |
| `prof_feedback_20261210/` | Completed-week weather runs used for Table 3 (`round2/gpu`, `round2/analysis`), statistical baselines (`round2/baselines`), bootstrap library (`bootlib.py`), phase CIs (`exp1_2`), real-time replay Korea/England (`exp3`, `round4/exp5`), pretraining separation (`exp4`), alert simulation (`exp5`, `round2/alarm`), FluNet snapshots (`round2/flunet`), magnitude analysis (`round3`) |
| `strict_chrono_20261213/` | Strictly chronological refitting (Table 4) |
| `kdca_replay_20261120/` | Archived KDCA bulletins: collection, parsing, publication lags |
| `weather_lag_20261209/` | Weather-availability arms, ablation arms with completed-week weather |
| `l1_l2_full_corpus_20261202/`, `matched_protocol_20261205/`, `l3_selection_20261202/`, `selection_calibration_controls_20261203/`, `l4_requantification_20261203/`, `l5_*` | Evaluation-bias experiments L1–L5 (Table 2) and matched ablations |
| `nopretrain_korea_only_20261206/` | Korea-only training without multinational pretraining (Appendix A6) |
| `emerging_timing_20261207/` | Epidemic-timing analysis (Appendix A2) |
| `eid_v30_audit_20261211/`, `eid_v31_final_audit_20261211/` | Scripts that assemble the final 12-method tables, peak/high-activity results, bootstrap variants and Figure 1B |
| `rerun_1011/` | Training library (`src/`), Korean input panels and pretraining-corpus builders |
| `external_country_candidates_20261122/`, `europe_pretraining_quality_20261122/` | Multinational corpus selection and quality checks |
| `availability_1111/`, `external_multicountry_20261119/`, `korea_allage_20261203/`, `forecast_2026_27_20261209/` | Only the input files and modules that the scripts above read (KDCA replay inputs, UK report parser, all-age KDCA series, extended 2026–27 panel) |

`source/` folders inside several experiments are frozen copies of the project's source tree at
the time of that run; only the modules imported by `run_job.py`/`engine.py`/`worker.py` are used
(`models.py`, `train.py`, `dataset.py`, `protocol.py`, `splits.py`, `source_windows.py`, ...).
The other scripts in those copies belong to earlier development stages and are kept so that
each frozen copy matches the hash recorded at run time.
