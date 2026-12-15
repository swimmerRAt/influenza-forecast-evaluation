"""EID v30 audit items 3/6: external 5 regions - split periods, window counts, pretraining cutoff, target exclusion and a
perturbation test (overseas source rows after 2022-01-03 cannot exist; target-region test values perturbed -> training arrays
unchanged). Frozen engine external_six_models_20261123/run_job.py, read-only, CPU."""
import sys, json, importlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; EX = ROOT / 'external_six_models_20261123'; OUT = Path(__file__).resolve().parents[1] / 'csv'
sys.path[:0] = [str(EX), str(EX / 'dependencies'), str(EX / 'source')]
rj = importlib.import_module('run_job'); D, T = rj.D, rj.T
from controls import prohibited
def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=0, atol=1e-8, equal_nan=True))
rows, cut, leak = [], [], []
for code in ['TW', 'CH', 'UK', 'FR', 'PT']:
    job = json.loads((EX / f'jobs/PP-Former_{code}_c2_s0/complete.json').read_text())['job'] if (EX / f'jobs/PP-Former_{code}_c2_s0/complete.json').exists() else None
    if job is None:
        job = json.loads(next((EX / 'jobs').glob(f'PP-Former_{code}_c*_s0/complete.json')).read_text())['job']
    meta = json.loads((EX / f'inputs/{code}/manifest.json').read_text())
    cfg, fds, (X, Y, A, Xv, Yv, Av), sc, sd, src, sp, audit, ng, cutoff = rj.prepare(job)
    fold = fds[0][1].fold
    r = dict(region=code, country=meta.get('country'), unit=meta.get('unit'), calendar=meta.get('calendar'), n_age_groups=len(meta['ages']),
             age_groups='|'.join(meta['ages']), train_seasons='|'.join(map(str, fold.train_seasons)), val_season=fold.val_season,
             cal_season=fold.cal_season, test_seasons='2024|2025', job_used=job['id'])
    for split in ['train', 'val', 'cal', 'test']:
        nk = 0; od = []
        for ai, fd in fds:
            for h in range(1, 5):
                o, t = fd.test_targets(h, split); nk += len(o); od += [fd.dates[i] for i in t]
        nw = sum(len(fd.windows(split)[0]) for _, fd in fds)
        pool = fds[0][1].dates[fds[0][1]._pool(split)]
        r[f'{split}_target_rows_start'] = str(pd.Timestamp(pool.min()).date()) if len(pool) else None
        r[f'{split}_target_rows_end'] = str(pd.Timestamp(pool.max()).date()) if len(pool) else None
        r[f'{split}_multi_horizon_windows'] = nw; r[f'{split}_per_horizon_keys'] = nk
    rows.append(r)
    d = pd.read_csv(EX / f'inputs/pretrain_{job["spec"]["source"]}.csv', parse_dates=['date'])
    ad = pd.DataFrame(audit)
    cut.append(dict(engine='External', region=code, job=job['id'], source_corpus=job['spec']['source'], pretrain_cutoff_exclusive=str(pd.Timestamp(cutoff).date()),
                    source_last_date=str(d.date.max().date()), source_systems=d.country.nunique(),
                    prohibited_labels_present=int(d.country.map(prohibited).sum()), korea_in_source=bool(d.country.str.contains('Korea').any()),
                    pretrain_train_windows=len(src[0]), pretrain_internal_val_windows=len(src[2]),
                    internal_train_last_target=str(ad.train_dependency_end.dropna().max()), internal_val_last_target=str(d.date.max().date()),
                    joint_finetune=bool(job['spec']['joint']), val_season_start=r['val_target_rows_start'],
                    source_after_val_start_rows=int((d.date >= pd.Timestamp(r['val_target_rows_start'])).sum())))
    # perturb target-region rows from first test target onward
    panel = pd.read_csv(EX / f'inputs/{code}/kr_weekly_panel.csv', parse_dates=['date'])
    t0 = pd.Timestamp(r['test_target_rows_start'])
    from controls import features
    p = panel.copy(); m = p.date >= t0; p.loc[m, 'ili'] = p.loc[m, 'ili'] * 2.5 + 7
    keep = [c for c in panel.columns]
    p = pd.concat([features(g) for _, g in p.groupby('age_group', sort=False)])[keep] if 'age_group' in p else p
    base = pd.concat([features(g) for _, g in panel.groupby('age_group', sort=False)])[keep]
    D._panel_cache = base.reset_index(drop=True)
    _, fdsA, (Xa, Ya, *_), sca, sda, *_ = rj.prepare(job)
    D._panel_cache = p.reset_index(drop=True)
    _, fdsB, (Xb, Yb, Aa, Xvb, Yvb, Avb), scb, sdb, *_ = rj.prepare(job)
    D._panel_cache = None
    same = close(Xa, Xb) and close(Ya, Yb) and close(sca.y_mu, scb.y_mu) and close(sca.y_sd, scb.y_sd) and close(sda, sdb) and \
        all(close(fa.feat_median, fb.feat_median) and close(fa.windows('val')[1], fb.windows('val')[1]) and close(fa.windows('cal')[1], fb.windows('cal')[1]) for (_, fa), (_, fb) in zip(fdsA, fdsB))
    leak.append(dict(engine='External', region=code, test=f'target-region ILI from first test target {t0.date()} onward perturbed',
                     unchanged=bool(same), checked='train/val/cal windows, scaler, SD, medians'))
pd.DataFrame(rows).to_csv(OUT / 'fold_configuration_detail_external.csv', index=False)
pd.DataFrame(cut).to_csv(OUT / 'pretraining_cutoff_audit_external.csv', index=False)
pd.DataFrame(leak).to_csv(OUT / 'leakage_perturbation_tests_external.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 50)
print(pd.DataFrame(rows).T.to_string()); print(pd.DataFrame(cut).T.to_string()); print(pd.DataFrame(leak).to_string())
