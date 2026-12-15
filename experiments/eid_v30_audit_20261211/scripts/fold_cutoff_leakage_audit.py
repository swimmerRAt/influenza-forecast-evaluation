"""EID v30 audit items 3, 4, 6: fold periods/sample counts, pretraining cutoffs, and perturbation leakage tests.
Uses the frozen engines (korea_six_models_20261123/run_job.py, external_six_models_20261123/run_job.py) read-only on CPU.
No training, no file in the experiment folders is written.

Lag maps audited: origin-week weather (paper / korea_six_models: ILI 1, DR 1, TEMP 0) and completed-week weather
(round2 lagw_*: ILI 1, DR 1, TEMP 1), exactly as prof_feedback_20261210/round2/gpu/worker.py patches protocol._lag_map."""
import sys, json, importlib, types
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / 'csv'
K6 = ROOT / 'korea_six_models_20261123'; EX = ROOT / 'external_six_models_20261123'

def load_engine(base):
    for m in ['run_job', 'train', 'dataset', 'protocol', 'splits', 'adapters', 'plan', 'models', 'controls']:
        sys.modules.pop(m, None)
    sys.path[:0] = [str(base), str(base / 'dependencies'), str(base / 'source')]
    rj = importlib.import_module('run_job')
    importlib.import_module('protocol')
    return rj

def set_lag(rj, ili, dr, tmp):
    PR = sys.modules['protocol']
    lm = PR._lag_map(ili, dr, tmp)
    PR.lag_map_of = lambda name, _lm=lm: dict(_lm)
    return lm

def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=0, atol=1e-8, equal_nan=True))   # perturbations are >= 1 unit

def span(dates, idx):
    if len(idx) == 0: return (None, None)
    return (str(pd.Timestamp(dates[min(idx)]).date()), str(pd.Timestamp(dates[max(idx)]).date()))

# ======================================================================= Korea
rj = load_engine(K6)
T, D = rj.T, rj.D
jobs = {f: json.loads((K6 / f'jobs/PP-Former_{f}_c2_s0/complete.json').read_text())['job'] for f in ['F2', 'F3', 'F4', 'F5']}
fold_rows, cut_rows, leak_rows = [], [], []
for lagname, lag in [('origin-week weather (1,1,0)', (1, 1, 0)), ('completed-week weather (1,1,1)', (1, 1, 1))]:
    lm = set_lag(rj, *lag)
    for f, job in jobs.items():
        cfg, fds, (X, Y, A, Xv, Yv, Av), sc, sd, src, sp, audit, ng, cutoff = rj.prepare(job)
        assert cfg.lag_map == lm, (cfg.lag_map, lm)
        fold = fds[0][1].fold
        rec = dict(engine='Korea', weather=lagname, fold=f, train_seasons='|'.join(map(str, fold.train_seasons)),
                   val_season=fold.val_season, cal_season=fold.cal_season, test_season=fold.test_season)
        for split in ['train', 'val', 'cal', 'test']:
            tgt_dates, org_dates, nwin, nkeys = [], [], 0, 0
            for ai, fd in fds:
                o, _, _ = fd.windows(split)
                nwin += len(o)
                if len(o):
                    org_dates += [fd.dates[t] for t in o]; tgt_dates += [fd.dates[t + 4] for t in o]
                for h in range(1, 5):
                    oo, tt = fd.test_targets(h, split)
                    nkeys += len(oo)
            pool_dates = fds[0][1].dates[fds[0][1]._pool(split)]
            rec[f'{split}_target_rows_start'] = str(pd.Timestamp(min(pool_dates)).date()) if len(pool_dates) else None
            rec[f'{split}_target_rows_end'] = str(pd.Timestamp(max(pool_dates)).date()) if len(pool_dates) else None
            rec[f'{split}_multi_horizon_windows'] = nwin
            rec[f'{split}_per_horizon_keys'] = nkeys
            rec[f'{split}_first_origin'] = str(pd.Timestamp(min(org_dates)).date()) if org_dates else None
            rec[f'{split}_last_origin'] = str(pd.Timestamp(max(org_dates)).date()) if org_dates else None
        rec['train_windows_used'] = len(X); rec['val_windows_used'] = len(Xv)
        fold_rows.append(rec)
        # --- pretraining cutoff audit (PP-Former c2 = big + joint)
        srcd = pd.read_csv(K6 / 'inputs/pretrain_big.csv', parse_dates=['date'])
        kept = srcd[srcd.date <= cutoff]
        Xp, Yp, Xq, Yq = src
        ad = pd.DataFrame(audit)
        earliest_test_origin = min(pd.Timestamp(fd.dates[o[0]]) for _, fd in fds for h in range(1, 5)
                                   for o, _ in [fd.test_targets(h)] if len(o))
        cut_rows.append(dict(engine='Korea', weather=lagname, fold=f, earliest_test_origin=str(earliest_test_origin.date()),
                             pretrain_cutoff_inclusive=str(pd.Timestamp(cutoff).date()),
                             cutoff_rule='date <= earliest test origin - 7 days',
                             source_rows_total=len(srcd), source_rows_kept=len(kept),
                             source_first_date=str(kept.date.min().date()), source_last_date_kept=str(kept.date.max().date()),
                             source_rows_after_cutoff_dropped=int((srcd.date > cutoff).sum()),
                             n_systems_kept=kept.country.nunique(), n_systems_with_windows=len(ad),
                             korea_in_source=bool(kept.country.astype(str).str.contains(r'(?i)(?:^|\|)(?:KR|KOR|Korea)(?:$|\|)').any()),
                             pretrain_train_windows=len(Xp), pretrain_internal_val_windows=len(Xq),
                             internal_split='per-system chronological 85/15 of kept rows; windows straddling the split discarded (12-week history purge)',
                             internal_val_first_dependency=str(ad.val_dependency_start.dropna().min()),
                             internal_val_last_target=str(kept.date.max().date()),
                             internal_train_last_target=str(ad.train_dependency_end.dropna().max()),
                             joint_finetune_external_windows=len(X) - sum(len(fd.windows('train')[0]) for _, fd in fds),
                             joint_external_last_target=str(ad.train_dependency_end.dropna().max()),
                             val_season_end=rec['val_target_rows_end'], cal_season_end=rec['cal_target_rows_end'],
                             source_after_val_end_rows=int((kept.date > pd.Timestamp(rec['val_target_rows_end'])).sum()),
                             source_after_cal_end_rows=int((kept.date > pd.Timestamp(rec['cal_target_rows_end'])).sum()),
                             source_after_latest_of_val_cal_rows=int((kept.date > max(pd.Timestamp(rec['val_target_rows_end']), pd.Timestamp(rec['cal_target_rows_end']))).sum())))

        # --- perturbation test A: source rows after cutoff changed -> source arrays and joint arrays identical
        orig_read = pd.read_csv
        def noisy_read(path, *a, **k):
            d = orig_read(path, *a, **k)
            if 'pretrain_' in str(path):
                m = d.date > cutoff
                rng = np.random.default_rng(1)
                for c in ['ili', 'delta_ili', 'ili_lag1', 'ili_lag2', 'ili_lag3', 'detection_rate', 'avg_temp']:
                    if c in d: d.loc[m, c] = d.loc[m, c] * 3 + rng.normal(0, 50, m.sum())
            return d
        rj.pd.read_csv = noisy_read
        try:
            _, _, (X2, Y2, A2, Xv2, Yv2, Av2), sc2, sd2, src2, sp2, *_ = rj.prepare(job)
        finally:
            rj.pd.read_csv = orig_read
        same = all(close(a, b) for a, b in zip(src, src2)) and close(X, X2) and close(Y, Y2) \
            and close(sc.x_mu, sc2.x_mu) and close(sp.x_mu, sp2.x_mu) and close(sp.y_sd, sp2.y_sd)
        leak_rows.append(dict(engine='Korea', weather=lagname, fold=f, test='overseas rows after pretraining cutoff perturbed',
                              unchanged=bool(same), checked='pretrain train/internal-val windows, joint FT arrays, Korean scaler, source scaler'))

        # --- perturbation test B: Korean rows from the first test-season target onward perturbed (raw ILI, DR, temps,
        #     derived features recomputed) -> train/val windows, scaler, medians, thresholds, SD identical
        panel = pd.read_csv(K6 / 'inputs/kr_weekly_panel.csv', parse_dates=['date'])
        t0 = pd.Timestamp(rec['test_target_rows_start'])
        sys.path.insert(0, str(K6 / 'source')); import data_prep as DP; sys.path.pop(0)
        def recompute(p, start, cols):
            p = p.copy(); rng = np.random.default_rng(2)
            m = p.date >= start
            for c in cols: p.loc[m, c] = p.loc[m, c] * 2.5 + rng.uniform(1, 30, m.sum())
            outs = []
            for a, g in p.groupby('age_group', sort=False):
                g = g.sort_values('date').copy()
                g['avg_temp'] = (g.min_temp + g.max_temp) / 2; g['temp_range'] = g.max_temp - g.min_temp
                g['days_since_peak'] = DP.days_since_peak(g.ili.to_numpy(float)); g['delta_ili'] = g.ili.diff()
                for base, lags in DP.LAGS.items():
                    for L in lags: g[f'{base}_lag{L}'] = g[base].shift(L)
                g['valid'] = g.observed & g.delta_ili.notna() & g.ili_lag3.notna()
                outs.append(g)
            return pd.concat(outs)
        pert = recompute(panel, t0, ['ili', 'detection_rate', 'min_temp', 'max_temp'])
        D._panel_cache = pert.reset_index(drop=True)   # in-memory: no CSV float round-trip
        try:
            _, fds3, (X3, Y3, A3, Xv3, Yv3, Av3), sc3, sd3, src3, *_ = rj.prepare(job)
        finally:
            D._panel_cache = None
        cal_same = all(close(fa.windows('cal')[1], fb.windows('cal')[1]) and
                       close(fa.windows('cal')[2], fb.windows('cal')[2]) for (_, fa), (_, fb) in zip(fds, fds3))
        thr_same = all(close(fa.high_threshold, fb.high_threshold) and close(fa.feat_median, fb.feat_median) and
                       close(fa.y_train, fb.y_train) for (_, fa), (_, fb) in zip(fds, fds3))
        same = close(X, X3) and close(Y, Y3) and close(Xv, Xv3) and close(Yv, Yv3) \
            and close(sc.x_mu, sc3.x_mu) and close(sc.y_mu, sc3.y_mu) and close(sc.y_sd, sc3.y_sd) \
            and close(sd, sd3) and all(close(a, b) for a, b in zip(src, src3)) and cal_same and thr_same
        leak_rows.append(dict(engine='Korea', weather=lagname, fold=f, test=f'Korean raw values from first test target row {t0.date()} onward perturbed',
                              unchanged=bool(same), checked='train/val/cal windows & targets, input scaler, target-delta mean/SD, sMAE SD, medians, q90 threshold, pretraining arrays'))

        # --- perturbation test C: for each test origin t, perturb raw data at weeks >= t (ILI/DR) and weather per lag;
        #     test windows at origin t must not change. Report the earliest raw week each input family depends on.
        fdA = fds[2][1]   # 7-12
        o1, _ = fdA.test_targets(1)
        sample = o1[[0, len(o1) // 2, -1]]
        p7 = panel[panel.age_group == fdA.age].sort_values('date').reset_index(drop=True)
        for t in sample:
            origin = pd.Timestamp(fdA.dates[t])
            for fam, cols in [('ILI', ['ili']), ('detection_rate', ['detection_rate']), ('weather', ['min_temp', 'max_temp'])]:
                for start_label, start in [('origin week row t', origin), ('row t-1', origin - pd.Timedelta(days=7))]:
                    pp_ = recompute(panel, start, cols)
                    D._panel_cache = pp_.reset_index(drop=True)
                    try:
                        fdB = T.FoldData(fdA.fold, fdA.age, seq_len=16, lag_map=cfg.lag_map)
                    finally:
                        D._panel_cache = None
                    changed = not close(fdA.window_at(np.array([t])), fdB.window_at(np.array([t])))
                    leak_rows.append(dict(engine='Korea', weather=lagname, fold=f, test=f'test window at origin {origin.date()} ({origin.day_name()}); perturb {fam} from {start_label} ({start.date()}) onward',
                                          unchanged=not changed, checked='15-channel input window for 7-12 at this origin'))
pd.DataFrame(fold_rows).to_csv(OUT / 'fold_configuration_detail_korea.csv', index=False)
pd.DataFrame(cut_rows).to_csv(OUT / 'pretraining_cutoff_audit_korea.csv', index=False)
pd.DataFrame(leak_rows).to_csv(OUT / 'leakage_perturbation_tests_korea.csv', index=False)
print(pd.DataFrame(fold_rows).T.to_string())
print(pd.DataFrame(cut_rows).T.to_string())
print(pd.DataFrame(leak_rows).to_string())
