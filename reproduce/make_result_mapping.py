"""Build PAPER_RESULT_MAPPING.csv: one row per manuscript number checked by the reproduce/ scripts, with
its location in the submitted manuscript (v53), metric, experimental condition, source file, the original
code that produced it, how it was verified here and the result.

Run after reproduce/verify_paper_numbers.py and reproduce/reproduce_table2.py (it reads their CSVs from
results/verification/). usage (from the repository root):  python reproduce/make_result_mapping.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / 'results' / 'verification'
PF = 'experiments/prof_feedback_20261210'
KOREA_PRED = (f'{PF}/round2/analysis/results/lagw_predictions_<model>.csv.gz; '
              f'{PF}/round2/baselines/results/baseline_points.csv.gz')
KOREA_COND = ('South Korea, 7 age groups x horizons 1-4, 4 test seasons 2022-23 to 2025-26 (4,690 points); '
              'neural models with completed-week weather; 1-week reporting delay')
L12 = 'experiments/eid_v30_audit_20261211/scripts/korea_latest12.py'

# section -> (manuscript location, condition, source of recomputed values, original code)
SECTIONS = {
    'Table 3': ('Main text, Table 3', KOREA_COND + '; other locations: Taiwan, Switzerland, England, France, Portugal',
                KOREA_PRED + '; experiments/external_six_models_20261123/summary/test_predictions.csv',
                L12 + '; experiments/eid_v30_audit_20261211/scripts/external_latest12.py'),
    'Table 4': ('Main text, Table 4', 'Strictly chronological refitting (4,480 common points) and matched-weather '
                'archived-release replay, Korea 2024-25 (672 points)',
                'experiments/strict_chrono_20261213/summary/all_test_points.csv.gz; '
                f'{PF}/round4/exp5/results/korea_scored_points.csv.gz',
                'experiments/strict_chrono_20261213/summarize.py; '
                f'{PF}/round4/exp5/score_exp5.py; {PF}/round4/exp5/baselines_replay.py'),
    'Results: replay': ('Main text, Results (Archived Surveillance Release Replay)', 'Matched-weather replay, 12 methods',
                        f'{PF}/round4/exp5/results/korea_scored_points.csv.gz', f'{PF}/round4/exp5/score_exp5.py'),
    'Abstract': ('Abstract', 'Matched-weather replay, PP-Former B_wlag -> D_dr_wlag',
                 f'{PF}/round4/exp5/results/korea_scored_points.csv.gz', f'{PF}/round4/exp5/score_exp5.py'),
    'Results: case study': ('Main text, Results (Case Study)', KOREA_COND, KOREA_PRED, L12),
    'Results: strict chronological': ('Main text, Results (Case Study, strictly chronological)',
                                      'Strictly chronological refitting, 4,480 common points', '',
                                      'experiments/strict_chrono_20261213/summarize.py'),
    'Results: other locations': ('Main text, Results (Case Study, other locations)', '5 other locations', '',
                                 'experiments/eid_v30_audit_20261211/scripts/external_latest12.py'),
    'Figure 1A / Results': ('Main text, Figure 1 panel A and Results (High Activity)',
                            KOREA_COND + '; target >= fold x age 90th percentile of test-period observations (536 points)',
                            KOREA_PRED, L12),
    'Results: high activity': ('Main text, Results (High Activity); Appendix A8.4',
                               KOREA_COND + '; high-activity subsets', KOREA_PRED,
                               L12 + f'; {PF}/round3/magnitude/magnitude.py (mean signed error)'),
    'Figure 1B / Results': ('Main text, Figure 1 panel B and Results (Peaks); Appendix Table A9-8',
                            KOREA_COND + '; 28 observed age group-season peaks', KOREA_PRED, L12),
    'Results: replay (matched weather, round4/exp5)': ('Main text, Results (Replay); Appendix A1.5',
                                                       'Matched-weather replay, Korea 2024-25', '',
                                                       f'{PF}/round4/exp5/score_exp5.py'),
    'Results: replay (origin-week weather, exp3)': ('Main text, Results (Replay); Figure 2; Appendix Table A1-3',
                                                    'Origin-week weather replay, Korea 2024-25 (672 points)', '',
                                                    f'{PF}/exp3/score_korea.py'),
    'Results: replay England (exp3)': ('Main text, Results (Replay); Figure 2', 'England replay (416 points)', '',
                                       f'{PF}/exp3/score_uk.py'),
    'Results: replay England': ('Main text, Results (Replay)', 'England replay, 12 methods', '',
                                f'{PF}/round4/exp5/score_exp5.py'),
}
T2_CODE = {
    'A3-1': ('experiments/l1_l2_full_corpus_20261202/persistence.py', 'L1/L2 persistence, Korea and 69 systems'),
    'A9-1': (f'{PF}/round2/l1l2_ci/l1l2_ci.py', 'L1/L2 persistence, paired 4-week moving blocks'),
    'A3-2': (f'{PF}/round3/l2_check/l2_setting_check.py', 'Matched L2: locked members, no delay vs 1-week delay, origin-week weather'),
    'A9-6': (f'{PF}/round3/l2_check/l2_setting_check.py', 'Matched L2, 4- and 8-week moving blocks'),
    'A3-3': ('experiments/matched_protocol_20261205/run.py (arm l3_pooled); interval code '
             'experiments/matched_protocol_20261205/phase_analysis.py', 'L3 fold-specific vs pooled selection'),
    'A3 text': ('experiments/matched_protocol_20261205/phase_analysis.py (intervals)', 'L3 pooled - fold-specific, 4-week blocks'),
    'A3-4': ('experiments/matched_protocol_20261205/l4.py; experiments/l4_requantification_20261203/run.py (footnote)',
             'L4 calibration data: fold-specific / pooled excluding evaluation season / pooled; target FPR 0.15'),
    'A3-5': ('experiments/l5_final_models_20261205/analyze.py', 'L5: 16- vs 26-week consecutive-observation requirement'),
    'L5': ('experiments/l5_final_models_20261205/analyze.py', 'L5: 16- vs 26-week consecutive-observation requirement'),
}


def t2_info(section):
    for k, v in T2_CODE.items():
        if k in section:
            return v
    if 'Table 2' in section:
        return T2_CODE['A3-4'] if 'FPR' in section else T2_CODE['A9-1']
    return ('', '')


def main():
    rows = []
    v = pd.read_csv(V / 'verify_paper_numbers.csv')
    for r in v.itertuples():
        loc, cond, src, code = SECTIONS.get(r.section, (r.section, '', '', ''))
        archived = r.kind == 'archived_csv'
        rows.append(dict(
            manuscript_location=loc, metric=r.item, condition=cond, reported_value=r.reported,
            source_file=r.source if archived and isinstance(r.source, str) else src,
            computing_code=code,
            verification_method=('read from the archived result file' if archived else
                                 'recomputed from archived point forecasts (reproduce/verify_paper_numbers.py)'),
            verified_value=r.recomputed_or_archived,
            verification_result='match' if r.match else 'MISMATCH'))
    t = pd.read_csv(V / 'reproduce_table2.csv')
    for r in t.itertuples():
        code, cond = t2_info(r.section + ' ' + r.item)
        res = 'match' if r.match else ('mismatch: ' + r.note if isinstance(r.note, str) and r.note else 'MISMATCH')
        rows.append(dict(
            manuscript_location=r.section.replace('Table 2', 'Main text, Table 2').replace('Appendix', 'Appendix'),
            metric=r.item, condition=cond, reported_value=r.reported, source_file=r.source, computing_code=code,
            verification_method='recomputed from archived point forecasts (reproduce/reproduce_table2.py)',
            verified_value=r.recomputed, verification_result=res))
    f = V / 'reproduce_korea_figure1.csv'
    if f.exists():
        loc = {'figure1a': 'Figure 1A (data)', 'figure1b': 'Figure 1B (data)', 'table3': 'Table 3, Korea (file)'}
        for r in pd.read_csv(f).itertuples():
            name = r.archived_file.split('/')[-1]
            where = next((v for k, v in loc.items() if name.startswith(k)), 'Figure 1B, peak breakdown (file)')
            rows.append(dict(
                manuscript_location=where, metric='all values of ' + name, condition='',
                reported_value='', source_file=r.archived_file,
                computing_code='experiments/eid_v30_audit_20261211/scripts/korea_latest12.py',
                verification_method='file re-computed by re-running the original analysis (reproduce/reproduce_korea_figure1.py)',
                verified_value=f'max abs difference {r.max_abs_diff}',
                verification_result='match' if r.reproduced else 'MISMATCH'))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / 'PAPER_RESULT_MAPPING.csv', index=False)
    print(out.verification_result.str.split(':').str[0].value_counts().to_string())


if __name__ == '__main__':
    main()
