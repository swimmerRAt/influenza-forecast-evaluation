"""EID v30 audit item 7: collect every saved bootstrap interval into one table (no recomputation except this audit's own files).
Each row keeps the original sign convention of its source; `direction` states it. Weather condition is labelled per source."""
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[2]; A = Path(__file__).resolve().parents[1] / 'csv'
PF = 'prof_feedback_20261210'
SPECS = [  # (path, experiment, weather condition, resampling, direction, script)
 (f'eid_v30_audit_20261211/csv/latest_12model_paired_comparisons_all_subsets.csv', 'Korea 12-model overall/high-activity/growth (this audit)', 'completed-week', 'paired block over origin weeks within season; MBB & CBB, 4 & 8 wk; 2,000; seeds 30000+', 'PP-Former minus comparator', 'eid_v30_audit_20261211/scripts/korea_latest12.py'),
 (f'eid_v30_audit_20261211/csv/latest_12model_peak_paired.csv', 'Korea 12-model 28-peak magnitude (this audit)', 'completed-week', '28 peaks iid & season-stratified; 2,000; seed 20261211', 'PP-Former minus comparator', 'eid_v30_audit_20261211/scripts/korea_latest12.py'),
 (f'eid_v30_audit_20261211/csv/external_12model_paired_comparisons.csv', 'External 5 regions 12-model (this audit)', 'n/a (no weather input)', 'per-region paired block over origins; MBB & CBB 4 & 8; 2,000; 5-region mean = mean of regional replicates', 'PP-Former minus comparator', 'eid_v30_audit_20261211/scripts/external_latest12.py'),
 (f'{PF}/round2/analysis/results/lagw_contrasts.csv', 'Completed-week rerun: lagw - paper, PP vs others, Exp1 ablations', 'completed-week (and paper origin-week for lagw-paper)', 'MBB 4/8; 2,000; seed 6600+block', 'first minus second as named in contrast', f'{PF}/round2/analysis/lagw_full.py'),
 (f'{PF}/round2/baselines/results/contrasts.csv', 'Baselines vs PP-Former (Korea + external, by phase)', 'origin-week (paper preds) for Korea PP', 'MBB 4/8; 2,000', 'as named', f'{PF}/round2/baselines/score.py'),
 (f'{PF}/round3/ext_baselines/external_overall_with_ci.csv', 'External 12 methods overall', 'n/a', 'MBB 4/8; 2,000; seed 9500+block+17*i', 'as named', f'{PF}/round3/ext_baselines/ext_overall.py'),
 (f'{PF}/round3/magnitude/paired_ci.csv', 'Magnitude subsets 12 methods', 'completed-week', 'MBB/CBB 4/8; 2,000; seed 11', 'comparator minus PP-Former', f'{PF}/round3/magnitude/magnitude.py'),
 (f'{PF}/round3/magnitude/peaks_paired_ci.csv', '28 peaks 12 methods', 'completed-week', 'iid & season-stratified over 28 peaks; 2,000; seed 5', 'comparator minus PP-Former', f'{PF}/round3/magnitude/magnitude.py'),
 (f'{PF}/round2/l1l2_ci/results/l1l2_intervals.csv', 'L1/L2/L1+L2 persistence (Korea, 59 countries)', 'n/a (persistence)', 'MBB 4/8; 2,000 (time blocks; country resampling also in file)', 'condition minus reference', f'{PF}/round2/l1l2_ci/l1l2_ci.py'),
 (f'{PF}/round3/l2_check/matched_l2_intervals.csv', 'Neural reporting-delay (L2) = manuscript table', 'origin-week', 'MBB 4/8; 2,000', 'P1b minus P0 (and model differences)', f'{PF}/round3/l2_check/l2_setting_check.py'),
 (f'{PF}/round2/analysis/results/delay2_contrasts.csv', '1-week vs 2-week delay (4,662 keys Korea; external)', 'completed-week weather lag 1 for d2 arm', 'MBB 4/8; 2,000', 'as named', f'{PF}/round2/analysis/delay2.py'),
 (f'{PF}/exp1_2/results/exp1_phase_intervals.csv', 'Exp1 component removal by phase', 'origin-week', 'MBB 4/8; 2,000', 'removed minus full', f'{PF}/exp1_2/exp1_phase_ci.py'),
 (f'{PF}/exp4/results/contrasts.csv', 'Exp4 pretraining x joint FT', 'origin-week', 'MBB 4/8; 2,000', 'as named', f'{PF}/exp4/analyze.py'),
 (f'{PF}/round2/interaction/results/interaction_lagw.csv', '2x2 interaction (paper & lagw)', 'both (column condition)', 'MBB 4/8; 2,000', 'as named', f'{PF}/round2/interaction/interaction.py'),
 (f'{PF}/exp5/results/classification_contrasts.csv', 'Alert simulation (Exp5)', 'origin-week', 'MBB 4/8; 2,000', 'as named', f'{PF}/exp5/alarm_sim.py'),
 (f'{PF}/round2/alarm/results/classification_contrasts_foldpooled.csv', 'Alert simulation fold-pooled (verified)', 'origin-week', 'MBB 4/8; 2,000', 'as named', f'{PF}/round2/alarm/verify_exp5.py'),
 (f'{PF}/round2/alarm/results/external_classification_contrasts.csv', 'Alert simulation external', 'n/a', 'block bootstrap; 2,000', 'as named', f'{PF}/round2/alarm/independent_eval.py'),
 (f'{PF}/round2/analysis/results/lagw_alarm_contrasts.csv', 'Alert simulation completed-week', 'completed-week', 'MBB 4/8; 2,000', 'as named', f'{PF}/round2/analysis/lagw_full.py'),
 (f'{PF}/exp3/results/korea_contrasts.csv', 'Archived-release replay (F4, 672 pts) arms', 'origin-week (paper lock)', 'MBB 4/8; 2,000', 'as named', f'{PF}/exp3/score_korea.py'),
 (f'{PF}/exp3/results/korea_contrasts_pp_vs_others.csv', 'Replay PP-Former vs others', 'origin-week', 'MBB 4/8; 2,000; seeds 20261214/20261218', 'PP-Former minus comparator', f'{PF}/exp3/score_pp_vs_others.py'),
 (f'{PF}/round2/flunet/replay_contrasts_lagw.csv', 'Replay incl. D_dr, completed-week models', 'completed-week', 'block bootstrap 4/8; 2,000', 'as named', f'{PF}/round2/flunet/score_replay.py'),
 (f'{PF}/round2/flunet/replay_contrasts_paper.csv', 'Replay incl. D_dr, paper models', 'origin-week', 'block bootstrap 4/8; 2,000', 'as named', f'{PF}/round2/flunet/score_replay.py'),
 ('v_l3_viii_aligned_20261206/block_bootstrap_intervals.csv', 'L3 model-selection bias (pooled 5-seed)', 'origin-week', 'block 4/8; 2,000', 'test-selected minus validation-selected (delta)', 'v_l3_viii_aligned_20261206'),
 ('matched_protocol_20261205/summary/paired_block_intervals.csv', 'Component ablation (matched protocol)', 'origin-week', 'block 4/8; 2,000', 'variant minus full (delta)', 'matched_protocol_20261205'),
 ('matched_protocol_20261205/summary/phase_calibrated_intervals.csv', 'Component ablation calibrated, by phase', 'origin-week', 'block 4/8; 2,000', 'variant minus full', 'matched_protocol_20261205'),
 ('nopretrain_korea_only_20261206/paired_block_intervals.csv', 'No pretraining / Korea only', 'origin-week', 'block 4/8; 2,000', 'variant minus full', 'nopretrain_korea_only_20261206'),
 ('korea_six_models_20261123/summary/paired_block_bootstrap.csv', 'Korea 6 neural (paper Table, origin-week)', 'origin-week', 'CBB 4/8; 2,000', 'comparator minus PP-Former', 'korea_six_models_20261123/summary.py'),
 ('forecast_2026_27_20261209/paper_2026_27/baselines_2026/paired_ci_2026.csv', '2026-27 exploratory baselines', 'origin-week (F5 lock)', 'block 2/4; 2,000', 'comparator minus PP-Former', 'forecast_2026_27_20261209/paper_2026_27/baselines_2026'),
]
rows = []
for path, exp, cond, res, direc, scr in SPECS:
    p = ROOT / path
    if not p.exists(): print('missing', path); continue
    d = pd.read_csv(p)
    lo = next((c for c in ['lower95', 'moving_4w_lower', 'strat_lower', 'strat_lo'] if c in d), None)
    if lo == 'moving_4w_lower':   # wide audit format -> long
        long = []
        for _, r in d.iterrows():
            for tag in ['moving_4w', 'moving_8w', 'circular_4w', 'circular_8w']:
                long.append({**{k: r[k] for k in d.columns if not k.startswith(('moving', 'circular'))}, 'estimate': r['difference'],
                             'lower95': r[f'{tag}_lower'], 'upper95': r[f'{tag}_upper'], 'bootstrap': tag})
        d = pd.DataFrame(long)
    elif lo in ('strat_lower', 'strat_lo'):
        hi = 'strat_upper' if lo == 'strat_lower' else 'strat_hi'
        il, ih = ('iid_lower', 'iid_upper') if 'iid_lower' in d else ('iid_lo', 'iid_hi')
        est = 'difference' if 'difference' in d else 'estimate'
        d = pd.concat([d.assign(estimate=d[est], lower95=d[lo], upper95=d[hi], bootstrap='season-stratified peaks'),
                       d.assign(estimate=d[est], lower95=d[il], upper95=d[ih], bootstrap='iid peaks')])
    if 'estimate' not in d:
        d['estimate'] = d['delta'] if 'delta' in d else d.get('delta_smae_comparator_minus_pp')
    if 'lower95' not in d: continue
    d['ci_excludes_0'] = (d.lower95 > 0) | (d.upper95 < 0)
    label_cols = [c for c in d.columns if c not in ('estimate', 'lower95', 'upper95', 'ci_excludes_0', 'boot_se', 'share_draws_le0', 'share_draws_ge0')]
    d['label'] = d[label_cols].astype(str).agg('; '.join, axis=1).str.slice(0, 400)
    d = d.assign(experiment=exp, weather_condition=cond, resampling=res, direction=direc, source_file=path, script=scr,
                 reps=d['valid_replicates'] if 'valid_replicates' in d else 2000,
                 complete_share=d['complete_share'] if 'complete_share' in d else np.nan,
                 multiple_comparison_adjustment='none (nominal 95%)')
    rows.append(d[['experiment', 'label', 'estimate', 'lower95', 'upper95', 'ci_excludes_0', 'reps', 'complete_share', 'weather_condition',
                   'resampling', 'direction', 'multiple_comparison_adjustment', 'source_file', 'script']])
B = pd.concat(rows, ignore_index=True)
B.to_csv(A / 'bootstrap_results.csv', index=False, float_format='%.6f')
print(B.groupby('experiment').agg(n=('estimate', 'size'), excl0=('ci_excludes_0', 'sum')).to_string())
print('rows with <2000 valid replicates:', int((pd.to_numeric(B.reps, errors='coerce') < 2000).sum()))
