"""Strictly chronological retrospective re-evaluation (feedback item 4) - training/evaluation engine.

Re-uses the frozen engine korea_six_models_20261123/run_job.py unchanged (its own SHA-256 manifest is checked) and overrides only:
  1. folds        train < validation < calibration < test (season start years)
                  F2: 2017 | 2018 | 2019 | 2022      F3: 2017-18 | 2019 | 2022 | 2023
                  F4: 2017-19, 2021* | 2022 | 2023 | 2024      F5: 2017-19, 2021*, 2022 | 2023 | 2024 | 2025
                  *2021-22: only the 10 post-masking weeks, which enter training statistics (scaler, medians, SD, clip) but form
                   no training window (16-week input span is masked), exactly as before.
  2. availability every row r used in a stage is published at origin r + 7 days (1-week ILI/detection-rate delay). A stage's
                  windows / keys are kept only if origin >= AVAIL[stage] = (last row used by all earlier stages) + 7 days.
                  The test availability also covers the statistical baselines (fit on all rows before the test season).
  3. pretraining  overseas pretraining and joint fine-tuning source restricted to rows dated <= AVAIL['val'] - 7 days, i.e.
                  data available before the first validation forecast (was: before the first test forecast).
  4. weather      ILI 1 week, detection rate 1 week, weather 1 week (last completed week) = Table A9-12 'completed-week' setting.
  5. determinism  torch.backends.cudnn.deterministic = True (Conv1d backward non-determinism found 2026-12-12).
Everything else (16-week input, 1-4 week horizons, 7 ages, features, 8 candidates per model, seeds 0-4, validation-only
selection, clip, scaler, losses, epochs, patience) is the frozen engine's."""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parent; K6 = P / 'korea_six_models_20261123'
def _load(name, path, extra):
    sys.path.insert(0, str(extra)); s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m
B = _load('run_job', K6 / 'run_job.py', K6)
import numpy as np, pandas as pd, torch
import protocol as PR, splits as S, dataset as D
T = B.T
torch.backends.cudnn.deterministic = True
B.D.PANEL = K6 / 'inputs/kr_weekly_panel.csv'
PR.lag_map_of = lambda name: PR._lag_map(1, 1, 1)

FOLDS = {'F2': (2022, 2018, [2017], 2019),
         'F3': (2023, 2019, [2017, 2018], 2022),
         'F4': (2024, 2022, [2017, 2018, 2019, 2021], 2023),
         'F5': (2025, 2023, [2017, 2018, 2019, 2021, 2022], 2024)}
AVAIL = {'F2': dict(val='2018-09-03', cal='2019-09-02', test='2022-09-05'),
         'F3': dict(val='2019-09-02', cal='2020-03-30', test='2023-09-04'),
         'F4': dict(val='2022-09-05', cal='2023-09-04', test='2024-09-02'),
         'F5': dict(val='2023-09-04', cal='2024-09-02', test='2025-09-01')}
def pretrain_cutoff(fid): return pd.Timestamp(AVAIL[fid]['val']) - pd.Timedelta(days=7)

def make_folds(nested=False):
    assert nested, 'strict engine defines nested (train/val/cal/test) folds only'
    out = []
    for fid, (te, va, tr, ca) in FOLDS.items():
        f = S.Fold(fid, te, va, list(tr), ca); f.avail = {k: pd.Timestamp(v) for k, v in AVAIL[fid].items()}; out.append(f)
    return out
T.make_folds = make_folds; S.make_folds = make_folds

_windows, _targets = D.FoldData.windows, D.FoldData.test_targets
def _keep(fd, origins, split):
    a = getattr(fd.fold, 'avail', {}).get(split)
    if a is None or len(origins) == 0: return np.ones(len(origins), bool)
    return pd.DatetimeIndex(fd.dates[origins]) >= a
def windows(self, split, multi_horizon=True):
    o, X, Y = _windows(self, split, multi_horizon); k = _keep(self, o, split)
    return o[k], X[k], Y[k]
def test_targets(self, h, split='test'):
    o, t = _targets(self, h, split); k = _keep(self, o, split)
    return o[k], t[k]
D.FoldData.windows = windows; D.FoldData.test_targets = test_targets
assert T.FoldData is D.FoldData

_k6_snapshot = B.check_snapshot
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_snapshot():
    _k6_snapshot()                                   # frozen engine, inputs, sources, vendor (korea_six_models manifest)
    m = json.loads((H / 'manifest.json').read_text())
    for name, value in m['hashes'].items():
        if sha(H / name) != value: raise RuntimeError(f'Frozen strict-protocol file changed: {name}')
B.check_snapshot = check_snapshot

def prepare(job, smoke=False):
    spec = job['spec']
    cfg = T.TrainConfig(seq_len=16, anchor=spec['anchor'], protocol='P1b_realtime', nested_folds=True, lr=spec['lr'],
                        loss_name=spec['loss'], pinball_q=.75)
    cfg.pretrain = spec['source'] is not None
    assert cfg.lag_map and all(v == 1 for v in cfg.lag_map.values()) and 'avg_temp' in cfg.lag_map
    if smoke: cfg.epochs = 2; cfg.pretrain_epochs = 2; cfg.freeze_epochs = 1; cfg.patience = 2
    fold = next(f for f in T.make_folds(nested=True) if f.fold_id == job['fold'])
    fds = [(i, T.FoldData(fold, a, seq_len=16, lag_map=cfg.lag_map)) for i, a in enumerate(T.AGE_GROUPS)]
    for _, fd in fds:                                   # stage ordering on the data actually used
        last_tr = pd.Timestamp(fd.dates[fd.tr_idx].max()); last_va = pd.Timestamp(fd.dates[fd.va_idx].max())
        last_cal = pd.Timestamp(fd.dates[fd.cal_idx].max())
        assert last_tr + pd.Timedelta(days=7) <= fold.avail['val'] and last_va + pd.Timedelta(days=7) <= fold.avail['cal']
        assert last_cal + pd.Timedelta(days=7) <= fold.avail['test']
    X, Y, A = T.collect(fds, 'train'); Xv, Yv, Av = T.collect(fds, 'val')
    assert len(X) > 0 and len(Xv) > 0
    n_groups = 7; source = None; audit = []; cutoff = None
    if cfg.pretrain:
        cutoff = pretrain_cutoff(job['fold'])
        d = pd.read_csv(K6 / 'inputs' / f'pretrain_{spec["source"]}.csv', parse_dates=['date'])
        d = d[d.date <= cutoff].copy()
        if d.country.astype(str).str.contains(r'(?i)(?:^|\|)(?:KR|KOR|Korea|Republic of Korea)(?:$|\|)').any():
            raise ValueError('Target country appears in source pretraining')
        ((Xp, Yp), (Xq, Yq)), audit = B.source_windows(d, cfg, Y)
        assert len(Xp) > 0 and len(Xq) > 0, 'empty pretraining source after strict cutoff'
        source = (Xp, Yp, Xq, Yq)
        if spec['joint']:
            n = min(len(X), len(Xp)); ix = np.random.default_rng(job['seed'] + 991).choice(len(Xp), n, replace=False)
            X = np.concatenate([X, Xp[ix]]); Y = np.concatenate([Y, Yp[ix]])
            A = np.concatenate([A, np.full(n, 7, dtype=int)]); n_groups = 8
    scaler = T.Scaler(X, Y, A, n_groups, False, cfg.anchor, T.FEATURES)
    sd = np.array([np.std(fd.y_train) + 1e-8 for _, fd in fds] + ([np.std(Yp) + 1e-8] if n_groups == 8 else []))
    sp = T.Scaler(Xp, Yp, np.zeros(len(Xp), int), 1, False, cfg.anchor, T.FEATURES) if source else None
    for array in (X, Y, A, Xv, Yv, Av): assert np.isfinite(array).all()
    return cfg, fds, (X, Y, A, Xv, Yv, Av), scaler, sd, source, sp, audit, n_groups, cutoff

_k6_source_windows = B.source_windows
B.prepare = prepare
B.ROOT = H            # jobs/, smoke/, selection_locked.json of this experiment; source_windows reads K6 below
def source_windows(d, cfg, Y):
    old = B.ROOT; B.ROOT = K6
    try: return _k6_source_windows(d, cfg, Y)
    finally: B.ROOT = old
B.source_windows = source_windows

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--job', required=True); p.add_argument('--evaluate', action='store_true')
    p.add_argument('--smoke', action='store_true'); a = p.parse_args()
    job = json.loads(a.job)
    B.evaluate(job) if a.evaluate else B.run(job, a.smoke)
