"""Check the numbers reported in the submitted manuscript (EID manuscript v53) against the files in
this repository.

Two kinds of check are made, and every row of the output says which one it is:
  * recomputed     - the value is recomputed here from archived point-level predictions with the
                     original aggregation code (experiments/prof_feedback_20261210/bootlib.py::macro).
  * archived_csv   - the value (usually a bootstrap confidence limit) is read from the archived
                     result file named in the `source` column. Whether those files are reproduced by
                     their original scripts is checked by reproduce/reproduce_korea_figure1.py.

A value matches when it equals the reported value after rounding to the number of decimals printed
in the manuscript (tolerance = half a unit in the last reported decimal).

Runs on CPU in about a minute; needs numpy and pandas only; no model weights.

usage: python reproduce/verify_paper_numbers.py
Outputs: results/verification/verify_paper_numbers.csv (one row per checked value) and
         results/verification/logs/verify_paper_numbers_<UTC time>.log (console output).
Exit code 0 = every value matches.
"""
import io
import sys
import contextlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'experiments'
PF = E / 'prof_feedback_20261210'
RT = ROOT / 'results' / 'tables'
RF = ROOT / 'results' / 'figures'
sys.path.insert(0, str(PF))
import bootlib as BL  # noqa: E402  (original aggregation code)

KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
NEURAL = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
BASE = {'Persistence': 'Persistence', 'Seasonal naive': 'Seasonal naive',
        'Climatology': 'Historical seasonal mean', 'AR (log)': 'Log-scale AR',
        'Seasonal AR': 'Seasonal AR', 'Analog': 'Analog'}
M12 = NEURAL + list(BASE.values())
results = []


def check(section, item, value, reported, decimals, kind='recomputed', source=''):
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    ok = abs(float(value) - reported) <= tol
    results.append(dict(section=section, item=item, kind=kind, recomputed_or_archived=float(value),
                        reported=reported, decimals=decimals, match=bool(ok), source=source))


def check_eq(section, item, value, reported, kind='recomputed', source=''):
    results.append(dict(section=section, item=item, kind=kind, recomputed_or_archived=value,
                        reported=reported, decimals='', match=bool(value == reported), source=source))


def contrast(df, label, block, subset=None):
    d = df[(df.contrast == label) & (df.block_weeks == block)]
    if subset is not None:
        d = d[d.subset == subset]
    assert len(d) == 1, (label, block, subset, len(d))
    return d.iloc[0]


def run():
    # ------------------------------------------------------------ Korea point predictions (4,690 test keys)
    keys = pd.read_csv(E / 'korea_six_models_20261123/summary/fixed_test_keys.csv', parse_dates=['date'])[KEY]
    assert len(keys) == 4690
    parts = []
    for m in NEURAL:
        d = pd.read_csv(PF / f'round2/analysis/results/lagw_predictions_{m}.csv.gz', parse_dates=['date', 'origin'])
        parts.append(d[d.split == 'test'].assign(model=m))
    b = pd.read_csv(PF / 'round2/baselines/results/baseline_points.csv.gz', parse_dates=['date', 'origin'], low_memory=False)
    bk = b[(b.region == 'Korea') & (b.split == 'test') & b.method.isin(BASE)].rename(columns={'method': 'model'})
    bk['model'] = bk.model.map(BASE)
    parts.append(bk)
    P = pd.concat([p[KEY + ['origin', 'y_true', 'sd', 'y_pred', 'model']] for p in parts], ignore_index=True)
    P = keys.merge(P, on=KEY, how='left')
    assert (P.groupby('model').size() == 4690).all() and P.y_pred.notna().all()
    P['err'] = (P.y_pred - P.y_true).abs() / P.sd
    P['serr'] = (P.y_pred - P.y_true) / P.sd
    P['season'] = P.fold
    kr = {m: BL.macro(P[P.model == m], 'err') for m in M12}

    # ------------------------------------------------------------ Table 3, South Korea column
    T3_KR = {'PP-Former': 0.546, 'PatchTST': 0.616, 'TimeMixer': 0.604, 'TimeBridge': 0.669,
             'iTransformer': 0.651, 'ModernTCN': 0.680, 'Persistence': 0.642, 'Seasonal AR': 0.733,
             'Seasonal naive': 0.906, 'Historical seasonal mean': 0.662, 'Log-scale AR': 0.584,
             'Analog': 0.605}
    for m, v in T3_KR.items():
        check('Table 3', f'South Korea | {m}', kr[m], v, 3)

    # ------------------------------------------------------------ Table 3, five other locations + mean
    ext = pd.read_csv(E / 'external_six_models_20261123/summary/test_predictions.csv', parse_dates=['date', 'origin'])
    REG = {'TW': 'Taiwan', 'CH': 'Switzerland', 'UK': 'England', 'FR': 'France', 'PT': 'Portugal'}
    T3_EXT = {  # Taiwan, Switzerland, England, France, Portugal, Mean
        'PP-Former': [0.504, 0.289, 0.170, 0.272, 0.216, 0.290],
        'PatchTST': [0.629, 0.365, 0.245, 0.319, 0.285, 0.369],
        'TimeMixer': [0.722, 0.341, 0.225, 0.346, 0.232, 0.373],
        'TimeBridge': [0.593, 0.323, 0.213, 0.334, 0.258, 0.344],
        'iTransformer': [0.651, 0.338, 0.230, 0.339, 0.290, 0.369],
        'ModernTCN': [0.661, 0.323, 0.226, 0.327, 0.279, 0.363],
        'Persistence': [0.534, 0.407, 0.296, 0.402, 0.347, 0.397],
        'Seasonal AR': [0.488, 0.302, 0.146, 0.246, 0.175, 0.271],
        'Seasonal naive': [0.712, 0.346, 0.288, 0.309, 0.342, 0.399],
        'Historical seasonal mean': [0.833, 0.308, 0.192, 0.392, 0.250, 0.395],
        'Log-scale AR': [0.514, 0.340, 0.225, 0.336, 0.257, 0.334],
        'Analog': [0.492, 0.345, 0.188, 0.351, 0.216, 0.319]}
    inv = {v: k for k, v in BASE.items()}
    ext_val = {}
    for m, vals in T3_EXT.items():
        region_vals = []
        for (r, name), v in zip(REG.items(), vals):
            if m in NEURAL:
                g = ext[(ext.fold == r) & (ext.model == m)].assign(ae=lambda x: (x.y_pred - x.y_true).abs() / x.sd)
            else:
                g = b[(b.region == r) & (b.method == inv[m])]
            s = BL.macro(g, 'ae')
            region_vals.append(s)
            check('Table 3', f'{name} | {m}', s, v, 3)
        ext_val[m] = float(np.mean(region_vals))
        check('Table 3', f'Mean of 5 locations | {m}', ext_val[m], vals[-1], 3)

    # ------------------------------------------------------------ Table 4 (common 4,480 keys; replay 672 points)
    S = pd.read_csv(E / 'strict_chrono_20261213/summary/all_test_points.csv.gz', parse_dates=['date'])
    ck = pd.read_csv(E / 'strict_chrono_20261213/summary/common_test_keys.csv', parse_dates=['date'])
    S = S.merge(ck[KEY], on=KEY)
    R = pd.read_csv(PF / 'round4/exp5/results/korea_scored_points.csv.gz', parse_dates=['origin', 'date'])
    T4 = {  # original common points, chronological, replay fixed delay (B_wlag), replay archived (D_dr_wlag)
        'PP-Former': [0.5819, 0.5240, 0.8300, 1.0077], 'PatchTST': [0.6573, 0.6052, 1.1143, 1.1997],
        'Log-scale AR': [0.6220, 0.6220, 1.0672, 1.1793], 'Analog': [0.6375, 0.6375, 0.9388, 1.0391],
        'TimeBridge': [0.7184, 0.6479, 1.0837, 1.1965], 'iTransformer': [0.6937, 0.6780, 1.2289, 1.3629],
        'Persistence': [0.6824, 0.6824, 1.3328, 1.5452], 'ModernTCN': [0.7338, 0.6942, 0.9516, 1.1443],
        'TimeMixer': [0.6477, 0.6995, 0.9987, 1.1821], 'Historical Seasonal Mean': [0.7032, 0.7032, 0.7194, 0.7194],
        'Seasonal AR': [0.7947, 0.7947, 0.7603, 0.8280], 'Seasonal Naive': [0.9687, 0.9687, 1.0676, 1.0676]}
    rep = {}
    for m, (old, new, bw, dw) in T4.items():
        for ver, v, col in [('old', old, 'Original, common points'), ('new', new, 'Chronological evaluation')]:
            g = S[(S.version == ver) & (S.model == m)]
            assert len(g) == 4480, (m, ver, len(g))
            check('Table 4', f'{col} | {m}', BL.macro(g, 'ae'), v, 4)
        for arm, v, col in [('B_wlag', bw, 'Replay, fixed delay (B_wlag)'), ('D_dr_wlag', dw, 'Replay, archived releases (D_dr_wlag)')]:
            g = R[(R.arm == arm) & (R.model == m)]
            assert len(g) == 672, (m, arm, len(g))
            rep[(arm, m)] = BL.macro(g, 'ae')
            check('Table 4', f'{col} | {m}', rep[(arm, m)], v, 4)
    order = sorted(T4, key=lambda m: rep[('D_dr_wlag', m)])
    check_eq('Results: replay', 'PP-Former rank among 12 under D_dr_wlag', order.index('PP-Former') + 1, 3)
    check('Abstract', 'Replay: PP-Former sMAE increase B_wlag -> D_dr_wlag (%)',
          100 * (rep[('D_dr_wlag', 'PP-Former')] / rep[('B_wlag', 'PP-Former')] - 1), 21.4, 1)

    # ------------------------------------------------------------ Results text: Korea and other locations
    src = 'results/tables/table3_korea_paired_comparisons.csv'
    pc = pd.read_csv(ROOT / src)
    r = pc[(pc.subset == 'all') & (pc.horizon == 'all') & (pc.comparator == 'Log-scale AR')].iloc[0]
    check('Results: case study', 'PP-Former minus log-scale AR', r.difference, -0.038, 3)
    check('Results: case study', 'PP-Former minus log-scale AR, 4-week moving CI lower', r.moving_4w_lower, -0.110, 3, 'archived_csv', src)
    check('Results: case study', 'PP-Former minus log-scale AR, 4-week moving CI upper', r.moving_4w_upper, 0.026, 3, 'archived_csv', src)
    check('Results: case study', 'PP-Former error lower than persistence (%)', 100 * (1 - kr['PP-Former'] / kr['Persistence']), 14.8, 1)
    sub = pc[(pc.subset == 'all') & (pc.horizon == 'all')]
    mov = sub[sub.comparator.isin(['Persistence'] + NEURAL[1:])]
    check_eq('Results: case study', 'Moving-block CIs (4w and 8w) exclude 0 for persistence and 5 neural comparators',
             bool(mov.moving_4w_excludes0.all() and mov.moving_8w_excludes0.all()), True, 'archived_csv', src)
    for c in ['TimeMixer', 'Persistence', 'Seasonal AR']:
        r = sub[sub.comparator == c].iloc[0]
        check_eq('Results: case study', f'8-week circular CI includes 0 | {c}', not bool(r.circular_8w_excludes0), True, 'archived_csv', src)

    src = 'results/tables/table4_strict_chronological_paired_contrasts.csv'
    sc = pd.read_csv(ROOT / src)
    sc4 = sc[(sc.block_weeks == 4) & (sc.kind == sc.kind.iloc[0])]
    r = sc4[sc4.contrast == 'PP-Former: new - old'].iloc[0]
    for f, v in [('estimate', -0.0579), ('lower95', -0.0931), ('upper95', -0.0274)]:
        check('Results: strict chronological', f'PP-Former new - old, {f}', r[f], v, 4, 'archived_csv', src)
    r = sc4[sc4.contrast == 'new: PP-Former - Log-scale AR'].iloc[0]
    for f, v in [('estimate', -0.0980), ('lower95', -0.1767), ('upper95', -0.0391)]:
        check('Results: strict chronological', f'new: PP-Former - Log-scale AR, {f}', r[f], v, 4, 'archived_csv', src)
    newc = sc[sc.contrast.str.startswith('new: PP-Former - ') & (sc.kind == sc.kind.iloc[0])]
    check_eq('Results: strict chronological', 'All 11 new: PP-Former - comparator CIs exclude 0 (4w and 8w moving)',
             bool(len(newc.contrast.unique()) == 11 and newc.ci_excludes_0.all()), True, 'archived_csv', src)
    src = 'results/tables/table4_strict_chronological_smae.csv'
    st = pd.read_csv(ROOT / src).set_index('model')
    check('Results: strict chronological', 'PP-Former sMAE with refit SDs', st.loc['PP-Former', 'new_retrained_newSD'], 0.5149, 4, 'archived_csv', src)
    check('Results: strict chronological', 'PP-Former sMAE after calibration', st.loc['PP-Former', 'new_retrained_calibrated'], 0.5454, 4, 'archived_csv', src)

    src = 'results/tables/table3_external_paired_comparisons.csv'
    check('Results: other locations', 'Mean difference seasonal AR vs PP-Former (PP - SAR)',
          ext_val['PP-Former'] - ext_val['Seasonal AR'], 0.019, 3)
    lead = {r: min(M12, key=lambda m: T3_EXT[m][i]) for i, r in enumerate(REG.values())}
    check_eq('Results: other locations', 'Locations where seasonal AR ranks first (from Table 3 values)',
             sum(v == 'Seasonal AR' for v in lead.values()), 4)

    # ------------------------------------------------------------ Figure 1A: high-activity points
    W = P.pivot_table(index=KEY + ['origin', 'season', 'y_true'], columns='model', values='err').reset_index()
    W.columns.name = None
    qt = W.groupby(['fold', 'age_group']).y_true.quantile(.9).rename('q90_test')
    W = W.join(qt, on=['fold', 'age_group'])
    ge, gt = W.y_true >= W.q90_test, W.y_true > W.q90_test
    check_eq('Figure 1A / Results', 'High-activity points (>= test q90)', int(ge.sum()), 536)
    check_eq('Figure 1A / Results', 'Threshold ties', int((ge & ~gt).sum()), 92)
    ha = {m: BL.macro(W[ge], m) for m in M12}
    top4 = sorted(ha, key=ha.get)[:4]
    check_eq('Figure 1A / Results', 'Four lowest sMAE at high activity (order)', ', '.join(top4),
             'PP-Former, Historical seasonal mean, TimeMixer, Seasonal AR')
    for m, v in [('PP-Former', 1.615), ('Historical seasonal mean', 1.628), ('TimeMixer', 1.636), ('Seasonal AR', 1.679)]:
        check('Figure 1A / Results', f'High-activity sMAE | {m}', ha[m], v, 3)
    for h, rk in zip([1, 2, 3, 4], [2, 1, 3, 4]):
        s = pd.Series({m: BL.macro(W[ge & (W.horizon == h)], m) for m in M12}).rank(method='min')
        check_eq('Figure 1A / Results', f'PP-Former rank at high activity, horizon {h}', int(s['PP-Former']), rk)
    nt = {m: BL.macro(W[gt], m) for m in M12}
    check('Results: high activity', 'Ties excluded: PP-Former', nt['PP-Former'], 1.742, 3)
    check('Results: high activity', 'Ties excluded: historical seasonal mean', nt['Historical seasonal mean'], 1.659, 3)
    # Mean signed error follows round3/magnitude/magnitude.py (item 8): high activity = target >= the
    # training-period 90th percentile (676 points), low activity = target < the training 50th percentile.
    q = pd.read_csv(PF / 'round3/magnitude/train_quantiles.csv')
    hi = P.merge(q[['fold', 'age_group', 'q90', 'q50']], on=['fold', 'age_group'])
    msg = {m: BL.macro(hi[(hi.model == m) & (hi.y_true >= hi.q90)], 'serr') for m in ['PP-Former', 'Seasonal AR']}
    low = BL.macro(hi[(hi.model == 'PP-Former') & (hi.y_true < hi.q50)], 'serr')
    check_eq('Results: high activity', 'Points with target >= training q90 (signed-error subset)',
             int(((hi.model == 'PP-Former') & (hi.y_true >= hi.q90)).sum()), 676)
    check('Results: high activity', 'Mean signed error, target >= training q90 | PP-Former', msg['PP-Former'], -1.51, 2)
    check('Results: high activity', 'Mean signed error, target >= training q90 | Seasonal AR', msg['Seasonal AR'], -0.51, 2)
    check('Results: high activity', 'Mean signed error, target < training q50 | PP-Former', low, 0.10, 2)

    src = 'results/figures/figure1a_high_activity_results.csv'
    fa = pd.read_csv(ROOT / src)
    fa_all = fa[(fa.subset == 'high_activity_testq90_ge') & (fa.horizon == 'all')].set_index('comparator')
    r = fa_all.loc['Historical seasonal mean']
    check('Results: high activity', 'HSM minus PP-Former', -r.difference, 0.013, 3, 'archived_csv', src)
    check('Results: high activity', 'HSM minus PP-Former, 4-week moving CI lower', -r.moving_4w_upper, -0.35, 2, 'archived_csv', src)
    check('Results: high activity', 'HSM minus PP-Former, 4-week moving CI upper', -r.moving_4w_lower, 0.39, 2, 'archived_csv', src)
    for c, v in [('Persistence', 0.241), ('Log-scale AR', 0.487)]:
        r = fa_all.loc[c]
        check('Results: high activity', f'{c} minus PP-Former', -r.difference, v, 3, 'archived_csv', src)
        allx = all(bool(r[f'{t}_excludes0']) for t in ['moving_4w', 'moving_8w', 'circular_4w', 'circular_8w'])
        check_eq('Results: high activity', f'{c}: all 4 block specifications exclude 0', allx, True, 'archived_csv', src)
    src = 'results/tables/table3_korea_smae_by_subset.csv'
    sb = pd.read_csv(ROOT / src)
    for subset, n, v in [('origin_time_high_lastobs_ge_trainq90', 612, 0.728), ('growth_phase_rising', 1435, 0.839)]:
        g = sb[(sb.subset == subset) & (sb.horizon.astype(str) == 'all')].set_index('model')
        check_eq('Results: high activity', f'{subset}: points', int(g.n_points.iloc[0]), n, 'archived_csv', src)
        check('Results: high activity', f'{subset}: PP-Former sMAE', g.loc['PP-Former', 'smae'], v, 3, 'archived_csv', src)
        check_eq('Results: high activity', f'{subset}: PP-Former lowest', int(g.loc['PP-Former', 'rank12']), 1, 'archived_csv', src)

    # ------------------------------------------------------------ Figure 1B: 28 historical peaks
    obs = W[W.horizon == 1][['fold', 'age_group', 'date', 'y_true']]
    peaks = obs.loc[obs.groupby(['fold', 'age_group']).y_true.idxmax()].rename(columns={'date': 'peak_week', 'y_true': 'obs_peak'})
    check_eq('Figure 1B / Results', 'Number of peaks', len(peaks), 28)
    pk = P.merge(peaks, left_on=['fold', 'age_group', 'date'], right_on=['fold', 'age_group', 'peak_week'])
    pk['ratio'] = pk.y_pred / pk.obs_peak
    S_ = pk.groupby(['model', 'horizon']).agg(e=('err', 'mean'), ratio=('ratio', 'mean')).reset_index()
    S_['rank'] = S_.groupby('horizon').e.rank(method='min')
    pp = S_[S_.model == 'PP-Former'].set_index('horizon')
    for h, v, rk in zip([1, 2, 3, 4], [1.48, 2.10, 2.63, 2.91], [2, 3, 5, 6]):
        check('Figure 1B / Results', f'PP-Former peak error, horizon {h}', pp.loc[h, 'e'], v, 2)
        check_eq('Figure 1B / Results', f'PP-Former peak rank, horizon {h}', int(pp.loc[h, 'rank']), rk)
    for h, m in zip([1, 2, 3, 4], ['PatchTST', 'Seasonal AR', 'Historical seasonal mean', 'Historical seasonal mean']):
        g = S_[S_.horizon == h]
        check_eq('Figure 1B / Results', f'Lowest peak error, horizon {h}', g.loc[g.e.idxmin(), 'model'], m)
    check('Figure 1B / Results', 'PP-Former forecast-to-observed ratio, horizon 1', pp.loc[1, 'ratio'], 0.74, 2)
    check('Figure 1B / Results', 'PP-Former forecast-to-observed ratio, horizon 4', pp.loc[4, 'ratio'], 0.36, 2)
    src = 'results/figures/figure1b_peak_paired.csv'
    fb = pd.read_csv(ROOT / src)
    for h, c, v in [(3, 'Historical seasonal mean', 0.581), (4, 'Historical seasonal mean', 0.854),
                    (3, 'Seasonal AR', 0.370), (4, 'Seasonal AR', 0.534)]:
        r = fb[(fb.horizon.astype(str) == str(h)) & (fb.comparator == c)].iloc[0]
        rec = pp.loc[h, 'e'] - S_[(S_.model == c) & (S_.horizon == h)].e.iloc[0]
        check('Figure 1B / Results', f'PP-Former minus {c}, horizon {h}', rec, v, 3)
        check_eq('Figure 1B / Results', f'PP-Former minus {c}, horizon {h}: season-stratified CI excludes 0',
                 bool(r.strat_excludes0), True, 'archived_csv', src)

    # ------------------------------------------------------------ Results: archived-release replay
    src = 'results/tables/table4_archived_replay_korea_contrasts.csv'
    kc = pd.read_csv(ROOT / src)
    for lab, blk, vals in [('PP-Former: D_dr_wlag - B_wlag', 4, (0.1778, 0.0486, 0.3644)),
                           ('PP-Former: D_dr_wlag - B_wlag', 8, (None, 0.0976, 0.3868)),
                           ('PP-Former: D_dr_wlag - D_wlag', 4, (-0.0012, -0.0039, 0.0010)),
                           ('D_dr_wlag: PP-Former - Seasonal AR', 4, (0.1798, 0.0365, 0.3732)),
                           ('D_dr_wlag: PP-Former - Seasonal AR', 8, (None, 0.1466, 0.3131)),
                           ('D_dr_wlag: PP-Former - Historical Seasonal Mean', 4, (0.2884, -0.0709, 0.7498)),
                           ('D_dr_wlag: PP-Former - Historical Seasonal Mean', 8, (None, 0.2351, 0.7450))]:
        r = contrast(kc, lab, blk)
        for f, v in zip(['estimate', 'lower95', 'upper95'], vals):
            if v is not None:
                check('Results: replay (matched weather, round4/exp5)', f'{lab}, {blk}-week, {f}', r[f], v, 4, 'archived_csv', src)
    # original origin-week weather replay (prof_feedback_20261210/exp3)
    src = 'experiments/prof_feedback_20261210/exp3/results/korea_contrasts.csv'
    k3 = pd.read_csv(ROOT / src)
    r = contrast(k3, 'PP-Former: D - B', 4)
    for f, v in zip(['estimate', 'lower95', 'upper95'], (0.178, 0.050, 0.359)):
        check('Results: replay (origin-week weather, exp3)', f'PP-Former D - B, 4-week, {f}', r[f], v, 3, 'archived_csv', src)
    src = 'experiments/prof_feedback_20261210/exp3/results/korea_arm_scores.csv'
    a3 = pd.read_csv(ROOT / src)
    a3 = a3[a3.model == 'PP-Former'] if 'model' in a3 else a3
    sc_ = a3.set_index('arm')['smae'] if 'arm' in a3 else None
    if sc_ is not None:
        check('Results: replay (origin-week weather, exp3)', 'PP-Former B', sc_['B'], 0.834, 3, 'archived_csv', src)
        check('Results: replay (origin-week weather, exp3)', 'PP-Former D', sc_['D'], 1.012, 3, 'archived_csv', src)
        check('Results: replay (origin-week weather, exp3)', 'PP-Former D vs B (%)', 100 * (sc_['D'] / sc_['B'] - 1), 21.3, 1, 'archived_csv', src)
        check('Results: replay (origin-week weather, exp3)', 'PP-Former D_same', sc_['D_same'], 0.925, 3, 'archived_csv', src)
        check('Results: replay (origin-week weather, exp3)', 'PP-Former D_same vs B (%)', 100 * (sc_['D_same'] / sc_['B'] - 1), 10.9, 1, 'archived_csv', src)
    # England (exp3)
    src = 'experiments/prof_feedback_20261210/exp3/results/uk_contrasts.csv'
    u3 = pd.read_csv(ROOT / src)
    r = contrast(u3, 'PP-Former: D - B', 4, 'all origins')
    for f, v in zip(['estimate', 'lower95', 'upper95'], (0.043, 0.018, 0.069)):
        check('Results: replay England (exp3)', f'PP-Former D - B, 4-week, {f}', r[f], v, 3, 'archived_csv', src)
    r = contrast(u3, 'PP-Former: D_same - B', 4, 'winter origins (Oct-May)')
    for f, v in zip(['estimate', 'lower95', 'upper95'], (0.002, -0.009, 0.011)):
        check('Results: replay England (exp3)', f'Oct-May PP-Former D_same - B, 4-week, {f}', r[f], v, 3, 'archived_csv', src)
    src = 'results/tables/table4_archived_replay_england_scores.csv'
    es = pd.read_csv(ROOT / src)
    es = es[(es.subset == 'all origins') & (es.arm == 'D')].set_index('model')
    check_eq('Results: replay England', 'England points', int(es.n.iloc[0]), 416, 'archived_csv', src)
    for m, v in [('Seasonal AR', 0.1805), ('PP-Former', 0.2136), ('Historical Seasonal Mean', 0.1923)]:
        check('Results: replay England', f'D sMAE | {m}', es.loc[m, 'smae'], v, 4, 'archived_csv', src)
    check_eq('Results: replay England', 'Lowest D sMAE', es.smae.idxmin(), 'Seasonal AR', 'archived_csv', src)
    src = 'results/tables/table4_archived_replay_england_contrasts.csv'
    ec = pd.read_csv(ROOT / src)
    r = contrast(ec, 'D: PP-Former - Seasonal AR', 4, 'all origins')
    for f, v in zip(['estimate', 'lower95', 'upper95'], (0.0331, -0.0261, 0.0795)):
        check('Results: replay England', f'D: PP-Former - Seasonal AR, 4-week, {f}', r[f], v, 4, 'archived_csv', src)
    r = contrast(ec, 'D: PP-Former - Historical Seasonal Mean', 4, 'all origins')
    check_eq('Results: replay England', 'D: PP-Former - HSM 4-week CI includes 0', bool(r.lower95 <= 0 <= r.upper95), True, 'archived_csv', src)


def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run()
        out = pd.DataFrame(results)
        pd.set_option('display.width', 220); pd.set_option('display.max_rows', 1000); pd.set_option('display.max_colwidth', 80)
        print(out.drop(columns=['source']).to_string(index=False))
        n_ok = int(out.match.sum())
        print(f'\n{n_ok}/{len(out)} values match the manuscript '
              f'({int((out.kind == "recomputed").sum())} recomputed from predictions, '
              f'{int((out.kind == "archived_csv").sum())} read from archived result files).')
        bad = out[~out.match]
        if len(bad):
            print('\nNOT MATCHING:')
            print(bad.to_string(index=False))
    text = buf.getvalue()
    print(text)
    dst = ROOT / 'results' / 'verification'
    (dst / 'logs').mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / 'verify_paper_numbers.csv', index=False)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (dst / 'logs' / f'verify_paper_numbers_{stamp}.log').write_text(
        f'command: python reproduce/verify_paper_numbers.py\nutc: {stamp}\npython: {sys.version.split()[0]}\n'
        f'numpy: {np.__version__}\npandas: {pd.__version__}\n\n' + text)
    sys.exit(0 if out.match.all() else 1)


if __name__ == '__main__':
    main()
