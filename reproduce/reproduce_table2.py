"""Recompute Table 2 (evaluation-design experiments L1-L5) and Appendix Tables A3-1 to A3-5, A9-1 and
A9-6 from archived point forecasts, and compare every value with the submitted manuscript (v53).

No model is trained and no archived file is modified. Every number is recomputed from point-level
forecasts and observations with the original aggregation and bootstrap code and seeds:

  L1/L2 persistence (A3-1, A9-1)   experiments/l1_l2_full_corpus_20261202/{korea,external}_paired_points.csv
                                   bootstrap as prof_feedback_20261210/round2/l1l2_ci/l1l2_ci.py (seeds 7100+b, 7300+97i+b)
  L2 neural, matched (A3-2, A9-6)  experiments/matched_protocol_20261205/summary/l2_predictions.csv (no delay)
                                   experiments/matched_protocol_20261205/baseline_predictions.csv (1-week delay)
                                   bootstrap as prof_feedback_20261210/round3/l2_check/l2_setting_check.py (seed 7600+b)
  L3 selection (A3-3)              matched_protocol_20261205/summary/l3_{single5,ensemble}_predictions.csv,
                                   baseline_predictions.csv, l5_final_models_20261205/paired_predictions.csv (Ridge-AT, GBM-AT)
                                   intervals as v_l3_viii_aligned_20261206/make_table.py (phase_analysis.intervals, seed 20261205+b)
  L4 calibration (A3-4)            matched_protocol_20261205/baseline_predictions.csv (final ensemble, cal + test splits);
                                   footnote: selection_calibration_controls_20261203/latest_pp_replayed_predictions.csv
                                   thresholds q75 from the training panel (FoldData), calibration as matched_protocol_20261205/l4.py
  L5 evaluation set (A3-5)         l5_final_models_20261205/paired_predictions.csv + evaluation_mask.csv

L4 needs the alert thresholds q75 (75th percentile of each fold's training ILI by age group). They are
recomputed from the Korean input panel when it is present (korea_six_models_20261123/inputs/kr_weekly_panel.csv,
not redistributed; see DATA_LICENSES.md) and otherwise read from the archived threshold file
l4_requantification_20261203/l4_thresholds.csv. PyTorch (CPU) is needed to import the original code. Output: results/verification/reproduce_table2.csv and a log in
results/verification/logs/.
usage (from the repository root):  python reproduce/reproduce_table2.py
"""
import contextlib
from decimal import Decimal, ROUND_HALF_UP
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'experiments'
PF = E / 'prof_feedback_20261210'
MP = E / 'matched_protocol_20261205'
OUT = ROOT / 'results' / 'verification'
sys.path.insert(0, str(PF))
import bootlib as BL  # noqa: E402  (original aggregation and bootstrap code)

results = []
archived = []


def same_as_archived(item, value, archived_value, archived_file):
    archived.append(dict(item=item, recomputed=float(value), archived=float(archived_value),
                         abs_diff=abs(float(value) - float(archived_value)),
                         match=bool(abs(float(value) - float(archived_value)) <= 1e-9), archived_file=archived_file))


def half_up(v, decimals):
    return Decimal(str(v)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def check(section, item, value, reported, decimals, source):
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    ok = abs(float(value) - reported) <= tol
    note = ''
    if not ok and abs(float(half_up(half_up(float(value), decimals + 1), decimals)) - reported) < 1e-12:
        note = (f'differs only by double rounding (value rounded half-up to {decimals + 1} decimals, '
                f'then to {decimals})')
    results.append(dict(section=section, item=item, kind='recomputed_from_point_forecasts',
                        recomputed=float(value), reported=reported, decimals=decimals,
                        match=bool(ok), note=note, source=source))
    return float(value)


def check_eq(section, item, value, reported, source):
    results.append(dict(section=section, item=item, kind='recomputed_from_point_forecasts',
                        recomputed=value, reported=reported, decimals='', match=bool(value == reported),
                        note='', source=source))


def score(d, col='y_pred'):
    e = (d[col] - d.y_true).abs() / d.sd
    return float(d.assign(_e=e).groupby(['fold', 'age_group', 'horizon'])._e.mean().groupby('fold').mean().mean())


KEY = ['fold', 'split', 'age_group', 'horizon', 'date']


ARCH_L1_FILE = 'experiments/prof_feedback_20261210/round2/l1l2_ci/results/l1l2_intervals.csv'
ARCH_L1 = pd.read_csv(ROOT / ARCH_L1_FILE)


def l1_l2_persistence():
    src = 'experiments/l1_l2_full_corpus_20261202/korea_paired_points.csv'
    conds = ['L1', 'L2', 'L1+L2']
    k = pd.read_csv(ROOT / src, parse_dates=['date', 'origin'])
    for c in ['reference'] + conds:
        k[f'ae_{c}'] = (k[c] - k.y_true).abs() / k.sd
    for c in conds:
        k[f'd_{c}'] = k[f'ae_{c}'] - k.ae_reference
    k['season'] = k.fold
    ref = BL.macro(k, 'ae_reference')
    for c, v in zip(['reference'] + conds, [0.6416, 0.5730, 0.5097, 0.4238]):
        check('Appendix Table A3-1', f'South Korea persistence sMAE | {c}', BL.macro(k, f'ae_{c}'), v, 4, src)
    ser = {**{f'd_{c}': (f'd_{c}', None) for c in conds}, 'ref': ('ae_reference', None)}
    dr = BL.boot(k, ser, 4, seed=7100 + 4)
    rep = {'L1': (-10.7, -13.0, -8.5), 'L2': (-20.6, -26.2, -15.2), 'L1+L2': (-33.9, -39.8, -28.2)}
    for c in conds:
        rel = 100 * dr[f'd_{c}'][0] / dr['ref'][0]
        est = 100 * BL.macro(k, f'd_{c}') / ref
        for lab, v, r in zip(['estimate', '4-week CI lower', '4-week CI upper'],
                             [est, np.quantile(rel, .025), np.quantile(rel, .975)], rep[c]):
            check('Table 2 / Appendix Table A9-1', f'South Korea persistence, {c} change % | {lab}', v, r, 1, src)
        a = ARCH_L1[(ARCH_L1.target == 'Korea persistence') & (ARCH_L1.contrast == f'{c} - reference') & (ARCH_L1.block_weeks == 4)].iloc[0]
        for col, v in [('rel_pct', est), ('rel_lower95', np.quantile(rel, .025)), ('rel_upper95', np.quantile(rel, .975))]:
            same_as_archived(f'Korea persistence {c} {col}', v, a[col], ARCH_L1_FILE)

    src = 'experiments/l1_l2_full_corpus_20261202/external_paired_points.csv'
    e = pd.read_csv(ROOT / src, parse_dates=['date', 'origin'])
    for c in ['reference'] + conds:
        e[f'ae_{c}'] = (e[c] - e.y_true).abs() / e.sd
    for c in conds:
        e[f'd_{c}'] = e[f'ae_{c}'] - e.ae_reference

    def sys_score(d, col):
        return d.groupby(['country', 'system', 'horizon'])[col].mean().groupby(['country', 'system']).mean().groupby('country').mean()
    pt = {c: sys_score(e, f'd_{c}') for c in conds}
    pref = sys_score(e, 'ae_reference')
    for c, v in zip(['reference'] + conds, [0.6187, 0.5513, 0.5360, 0.4397]):
        check('Appendix Table A3-1', f'69 surveillance systems persistence sMAE | {c}',
              float(sys_score(e, f'ae_{c}').mean()), v, 4, src)
    countries = sorted(e.country.unique())
    check_eq('Table 2 / Appendix Table A9-1', 'Countries represented outside South Korea', len(countries), 59, src)
    check_eq('Table 2 / Appendix Table A9-1', 'Surveillance systems outside South Korea', int(e.system.nunique()), 69, src)
    draws = {c: [] for c in conds + ['reference']}
    for i, cn in enumerate(countries):
        g = e[e.country == cn]
        s = {**{c: (f'd_{c}', None) for c in conds}, 'reference': ('ae_reference', None)}
        d = BL.boot(g, s, 4, seed=7300 + 97 * i + 4, season='system', cells=('horizon',))
        for c in s:
            draws[c].append(d[c][0])
    ref_d = np.nanmean(np.vstack(draws['reference']), 0)
    rep = {'L1': (-10.9, -12.1, -9.8), 'L2': (-13.4, -16.0, -11.0), 'L1+L2': (-28.9, -31.4, -26.6)}
    for c in conds:
        x = np.nanmean(np.vstack(draws[c]), 0)
        rel = 100 * x / ref_d
        est = 100 * float(pt[c].mean()) / pref.mean()
        for lab, v, r in zip(['estimate', '4-week CI lower', '4-week CI upper'],
                             [est, np.quantile(rel, .025), np.quantile(rel, .975)], rep[c]):
            check('Table 2 / Appendix Table A9-1', f'Outside South Korea persistence, {c} change % | {lab}', v, r, 1, src)
        a = ARCH_L1[ARCH_L1.target.str.contains('time-block') & (ARCH_L1.contrast == f'{c} - reference') & (ARCH_L1.block_weeks == 4)].iloc[0]
        for col, v in [('rel_pct', est), ('rel_lower95', np.quantile(rel, .025)), ('rel_upper95', np.quantile(rel, .975))]:
            same_as_archived(f'Outside South Korea persistence {c} {col}', v, a[col], ARCH_L1_FILE)


def l2_neural(base):
    src = 'experiments/matched_protocol_20261205/summary/l2_predictions.csv + baseline_predictions.csv'
    keys = pd.read_csv(E / 'korea_six_models_20261123/summary/fixed_test_keys.csv')
    p0 = pd.read_csv(MP / 'summary/l2_predictions.csv')
    k4 = ['fold', 'age_group', 'horizon', 'date']
    w = keys[k4].copy()
    models = ['PP-Former', 'PatchTST']
    for m in models:
        for name, d in [('P0', p0), ('P1b', base)]:
            t = d[d.model.eq(m) & d.split.eq('test')]
            x = keys[k4].merge(t[k4 + ['origin', 'y_true', 'sd', 'y_pred']], on=k4, how='left', validate='one_to_one')
            assert x.y_pred.notna().all() and len(x) == 4690
            w[f'{m}|{name}'] = ((x.y_pred - x.y_true).abs() / x.sd).to_numpy()
            w['origin'] = x.origin.to_numpy()
    w['season'] = w.fold
    for m in models:
        w[f'delay|{m}'] = w[f'{m}|P1b'] - w[f'{m}|P0']
    w['dd|PatchTST'] = w['delay|PatchTST'] - w['delay|PP-Former']
    ser = {c: (c, None) for c in w.columns if c.startswith(('delay|', 'dd|')) or c.endswith('|P0')}
    dr = {b: BL.boot(w, ser, b, seed=7600 + b) for b in [4, 8]}
    rep = {'PP-Former': dict(p0=0.4358, p1=0.5379, d=0.102, lo4=0.059, hi4=0.146, lo8=0.058, hi8=0.147,
                             rel=23.4, rlo=14.4, rhi=31.4),
           'PatchTST': dict(p0=0.4920, p1=0.6213, d=0.129, lo4=0.070, hi4=0.195, lo8=0.074, hi8=0.203,
                            rel=26.3, rlo=16.2, rhi=36.6)}
    for m in models:
        r = rep[m]
        p0s, p1s = BL.macro(w, f'{m}|P0'), BL.macro(w, f'{m}|P1b')
        check('Appendix Table A3-2', f'{m} sMAE, no delay', p0s, r['p0'], 4, src)
        check('Appendix Table A3-2', f'{m} sMAE, 1-week delay', p1s, r['p1'], 4, src)
        est = BL.macro(w, f'delay|{m}')
        check('Appendix Table A3-2 / Results', f'{m} increase in sMAE', est, r['d'], 3, src)
        x4 = dr[4][f'delay|{m}'][0]
        x8 = dr[8][f'delay|{m}'][0]
        check('Appendix Table A3-2 / Results', f'{m} increase, 4-week CI lower', np.quantile(x4, .025), r['lo4'], 3, src)
        check('Appendix Table A3-2 / Results', f'{m} increase, 4-week CI upper', np.quantile(x4, .975), r['hi4'], 3, src)
        check('Appendix Table A9-6', f'{m} increase, 8-week CI lower', np.quantile(x8, .025), r['lo8'], 3, src)
        check('Appendix Table A9-6', f'{m} increase, 8-week CI upper', np.quantile(x8, .975), r['hi8'], 3, src)
        af = 'experiments/prof_feedback_20261210/round3/l2_check/matched_l2_intervals.csv'
        ar = pd.read_csv(ROOT / af)
        for b, x in [(4, x4), (8, x8)]:
            a = ar[(ar.contrast == f'{m}: 1-week delay - no delay') & (ar.block_weeks == b)].iloc[0]
            same_as_archived(f'{m} matched L2 increase ({b}-week)', est, a.estimate, af)
            same_as_archived(f'{m} matched L2 {b}-week lower', np.quantile(x, .025), a.lower95, af)
            same_as_archived(f'{m} matched L2 {b}-week upper', np.quantile(x, .975), a.upper95, af)
        rel = 100 * x4 / dr[4][f'{m}|P0'][0]
        check('Appendix Table A9-6', f'{m} relative increase %', 100 * est / p0s, r['rel'], 1, src)
        check('Appendix Table A9-6', f'{m} relative increase %, 4-week CI lower', np.quantile(rel, .025), r['rlo'], 1, src)
        check('Appendix Table A9-6', f'{m} relative increase %, 4-week CI upper', np.quantile(rel, .975), r['rhi'], 1, src)
    est = BL.macro(w, 'dd|PatchTST')
    check('Appendix Table A9-6 / A9 text', 'PatchTST minus PP-Former delay increase', est, 0.027, 3, src)
    for b, lo, hi in [(4, -0.002, 0.060), (8, 0.003, 0.066)]:
        x = dr[b]['dd|PatchTST'][0]
        check('Appendix Table A9-6 / A9 text', f'PatchTST minus PP-Former, {b}-week CI lower', np.quantile(x, .025), lo, 3, src)
        check('Appendix Table A9-6 / A9 text', f'PatchTST minus PP-Former, {b}-week CI upper', np.quantile(x, .975), hi, 3, src)


def l3_selection(base, l5p):
    sys.path.insert(0, str(MP))
    import phase_analysis as PA  # original interval code (matched_protocol_20261205)
    src = 'experiments/matched_protocol_20261205/summary/l3_*_predictions.csv + baseline_predictions.csv'
    fixed = pd.read_csv(E / 'korea_six_models_20261123/summary/fixed_test_keys.csv')[KEY].sort_values(KEY).reset_index(drop=True)
    ctx = pd.read_csv(MP / 'summary/phase_context.csv')
    pooled = {'single': pd.read_csv(MP / 'summary/l3_single5_predictions.csv'),
              'ensemble': pd.read_csv(MP / 'summary/l3_ensemble_predictions.csv')}
    rep = {'PP-Former': dict(local=0.5379, single=0.5493, dsingle=0.0114, ensemble=0.5588, densemble=0.0209),
           'PatchTST': dict(local=0.6213, single=0.5984, dsingle=-0.0229, ensemble=0.5984, densemble=-0.0229)}
    cis = {('PP-Former', 'single'): (-0.0128, 0.0412), ('PP-Former', 'ensemble'): (-0.0032, 0.0476)}
    for m, r in rep.items():
        loc = base[base.model.eq(m) & base.split.eq('test')].sort_values(KEY).reset_index(drop=True)
        assert loc[KEY].astype(str).equals(fixed.astype(str))
        ls = score(loc)
        check('Table 2 / Appendix Table A3-3', f'{m} sMAE, fold-specific selection', ls, r['local'], 4, src)
        for name, d in pooled.items():
            t = d[d.model.eq(m) & d.split.eq('test')].sort_values(KEY).reset_index(drop=True)
            assert t[KEY].astype(str).equals(fixed.astype(str))
            ps = score(t)
            lab = 'pooled, single configuration' if name == 'single' else 'pooled, ensemble allowed'
            check('Table 2 / Appendix Table A3-3', f'{m} sMAE, {lab}', ps, r[name], 4, src)
            check('Appendix Table A3-3', f'{m} change, {lab}', ps - ls, r['d' + name], 4, src)
            if (m, name) in cis:
                x = loc[KEY + ['y_true', 'sd', 'y_pred']].rename(columns={'y_pred': 'full_pred'}).merge(
                    t[KEY + ['y_pred']], on=KEY, validate='one_to_one').merge(ctx, on=KEY, validate='one_to_one')
                x['delta'] = (x.y_pred - x.y_true).abs() / x.sd - (x.full_pred - x.y_true).abs() / x.sd
                with contextlib.redirect_stdout(io.StringIO()):
                    ci = PA.intervals(x)
                ci = ci[(ci.phase == 'all') & (ci.block_weeks == 4)].iloc[0]
                lo, hi = cis[(m, name)]
                check('Table 2 / Appendix A3 text', f'{m} change, {lab}, 4-week block CI lower', ci.lower95, lo, 4, src)
                check('Table 2 / Appendix A3 text', f'{m} change, {lab}, 4-week block CI upper', ci.upper95, hi, 4, src)
    src5 = 'experiments/l5_final_models_20261205/paired_predictions.csv'
    for m, v in [('Ridge-AT', 0.6446), ('GBM-AT', 0.6448)]:
        check('Appendix Table A3-3', f'{m} sMAE, fold-specific selection', score(l5p[l5p.model.eq(m)]), v, 4, src5)


def l4_calibration(base):
    sys.path.insert(0, str(E / 'selection_calibration_controls_20261203'))
    with contextlib.redirect_stdout(io.StringIO()):
        import analyze as A  # original alarm metrics and threshold bisection
    T = A.T
    # Event threshold q75 = 75th percentile of the fold's training ILI per age group (FoldData). The input
    # panel is not redistributed; without it the archived thresholds are used (identical for every
    # version and calibration mode in the archived file).
    tf = 'experiments/l4_requantification_20261203/l4_thresholds.csv'
    arch = pd.read_csv(ROOT / tf).groupby(['fold', 'age_group']).q75
    assert arch.nunique().max() == 1
    arch = arch.first().to_dict()
    panel = E / 'korea_six_models_20261123/inputs/kr_weekly_panel.csv'
    q75, denoms = {}, None
    if panel.exists():
        denoms = {}
        for f in A.FOLDS:
            for age in T.AGE_GROUPS:
                fd = T.FoldData(f, age, seq_len=16, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
                q75[f.fold_id, age] = fd.alarm_threshold
                denoms[f.fold_id, age] = float(np.std(fd.y_train)) + 1e-8
        for k, v in q75.items():
            same_as_archived(f'L4 threshold q75 {k[0]} {k[1]} (from input panel)', v, arch[k], tf)
        q_src = 'training panel (FoldData)'
    else:
        q75 = arch
        q_src = f'archived thresholds {tf} (input panel not present)'
    modes = ['local', 'pooled_exclude_test', 'pooled']

    def run(d, use_denoms):
        d = d.copy()
        if use_denoms and denoms is not None:
            new_sd = np.array([denoms[f, a] for f, a in zip(d.fold, d.age_group)])
            same_as_archived('L4 earlier model: max |sd column - training SD + 1e-8|',
                             float(np.max(np.abs(d.sd.to_numpy() - new_sd))), 0.0,
                             'selection_calibration_controls_20261203/latest_pp_replayed_predictions.csv')
            d['sd'] = new_sd
        d['q75'] = [q75[f, a] for f, a in zip(d.fold, d.age_group)]
        cal, test = d[d.split.eq('cal')].copy(), d[d.split.eq('test')].copy()
        assert len(test) == 4690
        cal['cal_season'] = cal.fold.map({f.fold_id: f.cal_season for f in A.FOLDS})
        rows = []
        for f in A.FOLDS:
            for mode in modes:
                c = (cal[cal.fold.eq(f.fold_id)] if mode == 'local' else
                     cal[cal.cal_season.ne(f.test_season)] if mode == 'pooled_exclude_test' else cal)
                mult = A.fit(c)
                rows.append(dict(fold=f.fold_id, mode=mode, **A.metrics(test[test.fold.eq(f.fold_id)], mult)))
        s = pd.DataFrame(rows)
        out = s.groupby('mode').agg(recall=('recall', 'mean'), fpr=('fpr', 'mean'), fpr_sd=('fpr', lambda v: v.std(ddof=1)))
        return out.loc[modes], score(test)

    src = f'experiments/matched_protocol_20261205/baseline_predictions.csv; q75 from {q_src}'
    pp = base[base.model.eq('PP-Former')]
    summ, s = run(pp, False)
    check('Appendix Table A3-4', 'Final PP-Former ensemble test sMAE', s, 0.5379, 4, src)
    rep = {'recall': (0.783, 0.782, 0.786), 'fpr': (0.146, 0.156, 0.154), 'fpr_sd': (0.103, 0.123, 0.113)}
    for col, vals in rep.items():
        for mode, v in zip(modes, vals):
            check('Appendix Table A3-4', f'{col} | {mode}', summ.loc[mode, col], v, 3, src)
    af = 'experiments/matched_protocol_20261205/l4/summary.csv'
    ar = pd.read_csv(ROOT / af).set_index('mode')
    for mode in modes:
        for col in ['recall', 'fpr', 'fpr_sd']:
            same_as_archived(f'L4 final ensemble {col} {mode}', summ.loc[mode, col], ar.loc[mode, col], af)
    check('Table 2 / Results', 'Sensitivity % | pooled excluding evaluation season', 100 * summ.loc['pooled_exclude_test', 'recall'], 78.2, 1, src)
    check('Table 2 / Results', 'Sensitivity % | pooled', 100 * summ.loc['pooled', 'recall'], 78.6, 1, src)
    check('Table 2 / Results', 'Mean FPR % | pooled excluding evaluation season', 100 * summ.loc['pooled_exclude_test', 'fpr'], 15.6, 1, src)
    check('Table 2 / Results', 'Mean FPR % | pooled', 100 * summ.loc['pooled', 'fpr'], 15.4, 1, src)
    check('Table 2', 'Between-season FPR SD (pp) | pooled excluding evaluation season', 100 * summ.loc['pooled_exclude_test', 'fpr_sd'], 12.3, 1, src)
    check('Table 2', 'Between-season FPR SD (pp) | pooled', 100 * summ.loc['pooled', 'fpr_sd'], 11.3, 1, src)

    src = f'experiments/selection_calibration_controls_20261203/latest_pp_replayed_predictions.csv; q75 from {q_src}'
    old = pd.read_csv(ROOT / src.split(';')[0])
    summ, s = run(old, True)
    check('Appendix Table A3-4 footnote', 'Earlier single-seed PP-Former test sMAE', s, 0.6685, 4, src)
    for col, vals in [('recall', (0.698, 0.704, 0.702)), ('fpr', (0.177, 0.162, 0.167))]:
        for mode, v in zip(modes, vals):
            check('Appendix Table A3-4 footnote', f'Earlier single-seed model {col} | {mode}', summ.loc[mode, col], v, 3, src)
    af = 'experiments/l4_requantification_20261203/l4_summary.csv'
    ar = pd.read_csv(ROOT / af)
    ar = ar[ar.version.eq('latest69_tableV_point')].set_index('mode')
    for mode in modes:
        for col, acol in [('recall', 'recall_macro'), ('fpr', 'fpr_macro'), ('fpr_sd', 'fpr_sd')]:
            same_as_archived(f'L4 earlier single-seed {col} {mode}', summ.loc[mode, col], ar.loc[mode, acol], af)


def l5_restriction(l5p):
    src = 'experiments/l5_final_models_20261205/paired_predictions.csv + evaluation_mask.csv'
    mask = pd.read_csv(E / 'l5_final_models_20261205/evaluation_mask.csv')
    check_eq('Results: L5', 'Evaluation points, 16-week requirement', len(mask), 4690, src)
    check_eq('Results: L5', 'Evaluation points, 26-week requirement', int(mask.retained.sum()), 4410, src)
    d = l5p.drop(columns='retained').merge(mask, on=KEY, how='left', validate='many_to_one')
    rep = {'PP-Former': (0.53791, 0.50812, -0.02978, '1 → 1'), 'Persistence': (0.64165, 0.61755, -0.02410, '3 → 5'),
           'Ridge-AT': (0.64456, 0.58738, -0.05718, '4 → 2'), 'GBM-AT': (0.64477, 0.59559, -0.04918, '5 → 4'),
           'PatchTST': (0.62129, 0.58907, -0.03221, '2 → 3')}
    full = {m: score(d[d.model.eq(m)]) for m in rep}
    rest = {m: score(d[d.model.eq(m) & d.retained]) for m in rep}
    rf, rr = pd.Series(full).rank(method='min'), pd.Series(rest).rank(method='min')
    for m, (a, b, c, rk) in rep.items():
        check('Appendix Table A3-5', f'{m} sMAE, all 4,690 points', full[m], a, 5, src)
        check('Appendix Table A3-5', f'{m} sMAE, 4,410 points', rest[m], b, 5, src)
        check('Appendix Table A3-5', f'{m} change in sMAE', rest[m] - full[m], c, 5, src)
        check_eq('Appendix Table A3-5', f'{m} rank change', f'{int(rf[m])} → {int(rr[m])}', rk, src)
    af = 'experiments/l5_final_models_20261205/table_vii_main.csv'
    ar = pd.read_csv(ROOT / af).set_index('model')
    for m in rep:
        same_as_archived(f'L5 {m} full', full[m], ar.loc[m, 'full'], af)
        same_as_archived(f'L5 {m} restricted', rest[m], ar.loc[m, 'restricted'], af)
    check_eq('Table 2 / Results', 'Models (of 5) that changed rank', int((rf != rr).sum()), 4, src)


def main():
    base = pd.read_csv(MP / 'baseline_predictions.csv')
    l5p = pd.read_csv(E / 'l5_final_models_20261205/paired_predictions.csv')
    l1_l2_persistence()
    l2_neural(base)
    l3_selection(base, l5p)
    l4_calibration(base)
    l5_restriction(l5p)
    r = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    r.to_csv(OUT / 'reproduce_table2.csv', index=False)
    a = pd.DataFrame(archived)
    a.to_csv(OUT / 'reproduce_table2_vs_archived.csv', index=False)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    lines = [f'reproduce_table2.py  {stamp}', f'{int(r.match.sum())}/{len(r)} values match the manuscript',
             f'{int(a.match.sum())}/{len(a)} recomputed values equal the archived result files (|diff| <= 1e-9; max {a.abs_diff.max():.2e})', '']
    lines += [f"{'OK ' if x.match else 'XX '} {x.section} | {x.item}: recomputed {x.recomputed} vs reported {x.reported}"
              for x in r.itertuples()]
    lines += [f"{'OK ' if x.match else 'XX '} archived | {x.item}: {x.recomputed} vs {x.archived} ({x.archived_file})"
              for x in a.itertuples()]
    (OUT / 'logs' / f'reproduce_table2_{stamp}.log').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:3]))
    for x in r[~r.match].itertuples():
        print('MISMATCH', x.section, '|', x.item, x.recomputed, 'vs', x.reported, '|', x.note)
    sys.exit(0 if a.match.all() and (r.match | r.note.ne('')).all() else 1)


if __name__ == '__main__':
    main()
