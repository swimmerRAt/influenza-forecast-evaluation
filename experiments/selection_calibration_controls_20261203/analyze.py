"""Saved-prediction controls; no training and no test-based model selection."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'l3_selection_20261202'))
import run as R
T, D = R.imports()
KEY = R.KEY
FOLDS = T.make_folds(nested=True)
FMAP = {f.fold_id: f for f in FOLDS}
MODES = ['local', 'pooled_exclude_test', 'pooled']
INPUTS = {}

def track(p):
    p = Path(p)
    INPUTS[str(p.relative_to(ROOT))] = R.sha(p)
    return p

def read(p):
    return pd.read_csv(track(p))

def norm(d):
    d = d.copy()
    d.date = pd.to_datetime(d.date, format='mixed').dt.strftime('%Y-%m-%d')
    return d

def export(d, name):
    d.to_csv(HERE/name, index=False)

def controls(validation, model):
    rows, candidates = [], []
    for f in FOLDS:
        for mode in MODES:
            donors = ([f.fold_id] if mode == 'local' else
                      [g.fold_id for g in FOLDS if mode == 'pooled' or g.val_season != f.test_season])
            v = validation[validation.fold.isin(donors)]
            scores = v.groupby('candidate').val_smae.mean()
            chosen = min(scores.index, key=lambda c: (scores[c], c))
            rows.append(dict(model=model, fold=f.fold_id, mode=mode, candidate=chosen,
                donor_folds='|'.join(donors), donor_seasons='|'.join(str(FMAP[g].val_season) for g in donors),
                n_tuning=int(v[v.candidate.eq(chosen)].n.sum()),
                target_season_present=any(FMAP[g].val_season == f.test_season for g in donors),
                later_tuning_season_present=any(FMAP[g].val_season > f.test_season for g in donors),
                later_donor_model_present=any(FMAP[g].test_season > f.test_season for g in donors)))
            candidates.extend(dict(model=model, fold=f.fold_id, mode=mode, candidate=c,
                                   selection_score=float(s)) for c, s in scores.items())
    return rows, candidates

def select_l3():
    choices, scores = [], []
    for model in R.PRIMARY + ['Persistence']:
        rows, cs = controls(read(R.HERE/'models'/model/'validation_scores.csv'), model)
        choices += rows
        scores += cs
    rows, cs = controls(read(R.HERE/'five_seed_legacy69/validation_scores.csv'), 'legacy69_ensemble')
    choices += rows
    scores += cs
    # Deliberately written before loading test predictions.
    R.dump(HERE/'selection_locked.json', dict(created=R.now(), choices=choices,
        candidate_scores=scores, protocol_sha256=R.sha(HERE/'PROTOCOL_KO.md')))
    export(pd.DataFrame(choices), 'l3_selection_and_donors.csv')
    export(pd.DataFrame(scores), 'l3_candidate_selection_scores.csv')
    return pd.DataFrame(choices)

def check_reference(d, expected, reference=None):
    d = R.sorted_frame(d.merge(expected, on=KEY, how='inner', validate='one_to_one'))
    pd.testing.assert_frame_equal(d[KEY], expected.sort_values(KEY).reset_index(drop=True))
    if reference is not None:
        R.same_reference(d, reference)
    return d

def legacy_ensemble():
    files = [ROOT/'rerun_1011/results'/f'preds_losszoo_P1b_realtime_s2_cj_A{a}{s}.csv'
             for a in [1, 3] for s in ['', '_s34a', '_hb', '_hb34']]
    raw = norm(pd.concat([read(p) for p in files], ignore_index=True))
    assert set(raw.protocol) == {'P1b_realtime'}
    ids = KEY + ['condition', 'family', 'seed']
    assert not raw.duplicated(ids).any()
    assert set(raw.condition) == {'A_mse', 'C_pinball75', 'weight_hi_L0.4'}
    groups = raw.groupby(KEY+['condition'])
    expected_members = {(f'peakaware_cj_A{a}', s) for a in [1, 3] for s in range(5)}
    assert groups.size().eq(10).all() and groups.y_true.nunique().eq(1).all()
    assert all(set(zip(g.family, g.seed)) == expected_members for _, g in groups)
    e = groups.agg(y_true=('y_true', 'first'), y_pred=('y_pred', 'mean')).reset_index()
    return e, raw

def old_alarm(raw69):
    other = pd.concat([read(ROOT/'rerun_1011/results'/f'preds_losszoo_P1b_realtime_s2_cj_A{a}_{s}.csv')
                       for a in [2, 4] for s in ['hb', 'hb34']], ignore_index=True)
    raw = norm(pd.concat([raw69, other], ignore_index=True))
    raw = raw[raw.condition.eq('weight_hi_L0.4')]
    assert not raw.duplicated(KEY+['family', 'seed']).any()
    groups = raw.groupby(KEY)
    members = {(f'peakaware_cj_A{a}', s) for a in [1, 2, 3, 4] for s in range(5)}
    assert groups.size().eq(20).all() and groups.y_true.nunique().eq(1).all()
    assert all(set(zip(g.family, g.seed)) == members for _, g in groups)
    return groups.agg(y_true=('y_true', 'first'), y_pred=('y_pred', 'mean')).reset_index()

def l3(choices, expected, legacy, denoms):
    frames, seasons = [], []
    ref = None
    for model in R.PRIMARY + ['Persistence', 'legacy69_ensemble']:
        if model == 'legacy69_ensemble':
            cache = legacy[legacy.split.eq('test')].rename(columns={'condition': 'candidate'}).copy()
            cache['sd'] = [denoms[f, a] for f, a in zip(cache.fold, cache.age_group)]
        else:
            cache = read(R.HERE/'models'/model/'test_predictions.csv')
            # Two selection rules can share the same checkpoint: verify duplicates first.
            assert cache.groupby(KEY+['candidate']).y_pred.nunique().eq(1).all()
            cache = cache.drop_duplicates(KEY+['candidate']).drop(columns=['mode', 'model'])
        for mode in MODES:
            sub = choices[(choices.model == model) & (choices['mode'] == mode)]
            blocks = [cache[cache.fold.eq(r.fold) & cache.candidate.eq(r.candidate)] for r in sub.itertuples()]
            d = check_reference(pd.concat(blocks, ignore_index=True), expected, ref)
            if ref is None:
                ref = d
            d['model'] = model
            d['mode'] = mode
            frames.append(d)
            for f, g in d.groupby('fold'):
                seasons.append(dict(model=model, mode=mode, fold=f, smae=R.score(g), n=len(g)))
    predictions = pd.concat(frames, ignore_index=True)
    sea = pd.DataFrame(seasons)
    export(predictions, 'l3_paired_predictions.csv')
    export(sea, 'l3_season_scores.csv')
    summary = sea.groupby(['model', 'mode']).smae.mean().unstack().reindex(columns=MODES)
    summary['pooled_minus_excluded'] = summary.pooled-summary.pooled_exclude_test
    summary['excluded_minus_local'] = summary.pooled_exclude_test-summary.local
    export(summary.reset_index(), 'l3_summary.csv')
    # Existing local / pooled results must be exactly reproduced.
    original = read(R.HERE/'comparison.csv').set_index('model')
    for model in R.PRIMARY+['Persistence']:
        np.testing.assert_allclose(summary.loc[model, ['local', 'pooled']].to_numpy(float),
            original.loc[model, ['local_smae', 'pooled_smae']].to_numpy(float), atol=1e-12, rtol=0)
    return predictions, summary

def metrics(d, multiplier):
    positive = d.y_true.to_numpy() >= d.q75.to_numpy()
    alarm = d.y_pred.to_numpy() >= multiplier*d.q75.to_numpy()
    tp, fp = int((positive & alarm).sum()), int((~positive & alarm).sum())
    fn, tn = int((positive & ~alarm).sum()), int((~positive & ~alarm).sum())
    assert tp+fn > 0 and fp+tn > 0
    return dict(n=len(d), tp=tp, fp=fp, fn=fn, tn=tn,
        recall=tp/(tp+fn), fpr=fp/(fp+tn), false_alarm_ratio=fp/(tp+fp) if tp+fp else np.nan)

def fit(d):
    assert len(d) >= 20
    negative = d.y_true.to_numpy() < d.q75.to_numpy()
    assert negative.sum() > 0
    lo, hi = .2, 5.
    for _ in range(40):
        mid = (lo+hi)/2
        fpr = ((d.y_pred.to_numpy() >= mid*d.q75.to_numpy()) & negative).sum()/negative.sum()
        if fpr > .15:
            lo = mid
        else:
            hi = mid
    # Preserve original implementation exactly, including finite bisection tolerance.
    return (lo+hi)/2

def l4(versions, expected, denoms, q75):
    decisions, rows, audit, thresholdrows = [], [], [], []
    for version, d in versions.items():
        d = d.copy()
        d['sd'] = [denoms[f, a] for f, a in zip(d.fold, d.age_group)]
        d['q75'] = [q75[f, a] for f, a in zip(d.fold, d.age_group)]
        te = check_reference(d[d.split.eq('test')], expected)
        cal = d[d.split.eq('cal')].copy()
        assert not cal.duplicated(KEY).any()
        cal['cal_season'] = cal.fold.map({f.fold_id: f.cal_season for f in FOLDS})
        for f in FOLDS:
            for mode in MODES + ['pooled_past_cal_dates']:
                c = (cal[cal.fold.eq(f.fold_id)] if mode == 'local' else
                     cal[cal.cal_season.ne(f.test_season)] if mode == 'pooled_exclude_test' else
                     cal[cal.cal_season.lt(f.test_season)] if mode == 'pooled_past_cal_dates' else cal)
                mult = fit(c)
                cm = metrics(c, mult)
                donor = sorted(c.fold.unique())
                audit.append(dict(version=version, fold=f.fold_id, mode=mode, multiplier=mult,
                    n_cal=len(c), positive_cal=cm['tp']+cm['fn'], negative_cal=cm['fp']+cm['tn'],
                    calibration_fpr=cm['fpr'], target_fpr=.15,
                    donor_folds='|'.join(donor), donor_seasons='|'.join(str(FMAP[g].cal_season) for g in donor),
                    target_season_present=bool(c.cal_season.eq(f.test_season).any()),
                    later_calibration_season_present=bool(c.cal_season.gt(f.test_season).any()),
                    later_donor_model_present=any(FMAP[g].test_season > f.test_season for g in donor)))
                g = te[te.fold.eq(f.fold_id)].copy()
                rows.append(dict(version=version, fold=f.fold_id, mode=mode, multiplier=mult, **metrics(g, mult)))
                g['version'] = version
                g['mode'] = mode
                g['event'] = g.y_true.ge(g.q75)
                g['alarm'] = g.y_pred.ge(mult*g.q75)
                g['threshold'] = mult*g.q75
                decisions.append(g)
                for age in T.AGE_GROUPS:
                    thresholdrows.append(dict(version=version, fold=f.fold_id, mode=mode, age_group=age,
                                              q75=q75[f.fold_id, age], threshold=mult*q75[f.fold_id, age]))
    sea = pd.DataFrame(rows)
    summary = []
    for (version, mode), g in sea.groupby(['version', 'mode']):
        total = g[['tp', 'fp', 'fn', 'tn']].sum()
        summary.append(dict(version=version, mode=mode, recall_macro=g.recall.mean(), fpr_macro=g.fpr.mean(),
            fpr_sd=g.fpr.std(ddof=1), fpr_min=g.fpr.min(), fpr_max=g.fpr.max(),
            fpr_range=g.fpr.max()-g.fpr.min(), false_alarm_ratio_macro=g.false_alarm_ratio.mean(),
            recall_micro=total.tp/(total.tp+total.fn), fpr_micro=total.fp/(total.fp+total.tn),
            false_alarm_ratio_micro=total.fp/(total.tp+total.fp)))
    export(pd.DataFrame(summary), 'l4_summary.csv')
    export(sea, 'l4_season_metrics.csv')
    export(pd.DataFrame(audit), 'l4_calibration_audit.csv')
    export(pd.DataFrame(thresholdrows), 'l4_thresholds.csv')
    export(pd.concat(decisions, ignore_index=True), 'l4_decisions.csv')
    # Regression check: old mixed-corpus result is a reference, never the 69-only result.
    old = read(ROOT/'rerun_1011/results/final_alarm_perfold_1102.csv')
    for row in old.itertuples():
        mode = 'local' if row.rule == 'fold-local' else 'pooled'
        g = sea[(sea.version == 'historical_mixed69_40_alarm') & (sea.fold == row.fold) & (sea['mode'] == mode)].iloc[0]
        np.testing.assert_allclose([g.multiplier, g.recall, g.fpr],
            [row.threshold_multiple, row.recall, row.far], atol=1e-12, rtol=0)
    return pd.DataFrame(summary)

def l5(predictions, expected):
    rows = []
    for fold in FOLDS:
        for age in T.AGE_GROUPS:
            fd = T.FoldData(fold, age, seq_len=26, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            for h in range(1, 5):
                _, targets = fd.test_targets(h)
                rows.extend(dict(fold=fold.fold_id, split='test', age_group=age, horizon=h,
                                 date=str(pd.Timestamp(fd.dates[j]).date())) for j in targets)
    subset = expected.merge(pd.DataFrame(rows), on=KEY, how='inner', validate='one_to_one')
    assert len(subset) == 4410
    mask = expected.merge(subset.assign(retained=True), how='left', on=KEY)
    mask['retained'] = mask.retained.eq(True)
    export(mask, 'l5_point_mask.csv')
    assert mask.loc[~mask.retained].fold.unique().tolist() == ['F2']
    export(mask.groupby(['fold', 'horizon']).retained.agg(['size', 'sum']).reset_index(), 'l5_counts.csv')
    out, cellrows = [], []
    for (model, mode), d in predictions.groupby(['model', 'mode']):
        for pointset, keys in [('fixed4690', expected), ('restricted4410', subset)]:
            g = d.merge(keys, on=KEY, how='inner', validate='one_to_one')
            out.append(dict(model=model, mode=mode, pointset=pointset, n=len(g), smae=R.score(g)))
            for f, sub in g.groupby('fold'):
                cellrows.append(dict(model=model, mode=mode, pointset=pointset, fold=f, n=len(sub), smae=R.score(sub)))
    out = pd.DataFrame(out)
    comparisons = []
    for mode in MODES:
        for pointset in ['fixed4690', 'restricted4410']:
            g = out[(out['mode'] == mode) & (out.pointset == pointset)].set_index('model')
            ridge = g.loc['Ridge-AT', 'smae']
            for pp in ['PP-Former', 'legacy69_ensemble']:
                val = g.loc[pp, 'smae']
                comparisons.append(dict(pp_version=pp, mode=mode, pointset=pointset, n=int(g.loc[pp, 'n']),
                    pp_smae=val, ridge_smae=ridge, pp_minus_ridge=val-ridge,
                    pp_improvement_pct=100*(ridge-val)/ridge))
    export(out, 'l5_scores.csv')
    export(pd.DataFrame(cellrows), 'l5_season_scores.csv')
    export(pd.DataFrame(comparisons), 'l5_comparison.csv')
    return pd.DataFrame(comparisons)

def main():
    for p in [HERE/'PROTOCOL_KO.md', Path(__file__), ROOT/'l3_selection_20261202/run.py',
              R.SOURCE/'source/dataset.py', R.SOURCE/'source/splits.py', R.SOURCE/'source/protocol.py',
              R.SOURCE/'inputs/kr_weekly_panel.csv', R.SOURCE/'inputs/pretrain_big.csv',
              ROOT/'rerun_1011/src/final_alarm_perfold_1102.py', ROOT/'rerun_1011/src/improve_stage2.py']:
        track(p)
    choices = select_l3()
    expected = read(R.SOURCE/'summary/fixed_test_keys.csv').sort_values(KEY).reset_index(drop=True)
    denoms, q75, foldrows = {}, {}, []
    for fold in FOLDS:
        foldrows.append(dict(fold=fold.fold_id, train_seasons='|'.join(map(str, fold.train_seasons)),
            tuning_season=fold.val_season, calibration_season=fold.cal_season, test_season=fold.test_season))
        for age in T.AGE_GROUPS:
            fd = T.FoldData(fold, age, seq_len=16, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            denoms[fold.fold_id, age] = float(np.std(fd.y_train))+1e-8
            q75[fold.fold_id, age] = fd.alarm_threshold
    export(pd.DataFrame(foldrows), 'fold_seasons.csv')
    legacy, raw = legacy_ensemble()
    preds, s3 = l3(choices, expected, legacy, denoms)
    audit = []
    for (model, mode, horizon), g in preds.groupby(['model', 'mode', 'horizon']):
        audit.append(dict(model=model, mode=mode, horizon=horizon, n=len(g), smae=R.score(g)))
    export(pd.DataFrame(audit), 'table_v_horizon_audit.csv')
    replay = read(HERE/'latest_pp_replayed_predictions.csv')
    replay_checks = json.loads(track(HERE/'replay_checks.json').read_text())
    assert replay_checks['passed']
    for name, digest in replay_checks['inputs'].items():
        assert R.sha(ROOT/name) == digest
        INPUTS[name] = digest
    s4 = l4(dict(legacy69_alarm=legacy[legacy.condition.eq('weight_hi_L0.4')].drop(columns='condition'),
                 latest69_tableV_point=replay,
                 historical_mixed69_40_alarm=old_alarm(raw)), expected, denoms, q75)
    s5 = l5(preds, expected)
    R.dump(HERE/'input_manifest.json', INPUTS)
    R.dump(HERE/'checks.json', dict(passed=True, new_training=False, n_fixed=4690, n_restricted=4410,
        same_keys_targets_sd=True, exact_legacy69_2arms_5seeds=True,
        original_l3_reproduced=True, original_mixed_alarm_reproduced=True,
        latest_replay_verified=True, sd_ddof=1, season_count=4,
        no_claim_of_pure_leakage_or_leak_free_control=True))
    print('L3\n', s3.to_string())
    print('L4\n', s4.to_string(index=False))
    print('L5\n', s5.to_string(index=False))

if __name__ == '__main__':
    main()
