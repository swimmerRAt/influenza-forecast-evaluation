"""Round 4 / Exp 5 (feedback 3+5), Korea: the paper's locked F4 ensembles (korea_six_models_20261123/selection_locked.json,
same checkpoints as exp3) replayed under additional information sets. No retraining, no tuning.
Arms (exp3 definitions; ILI vintages = 44 KDCA bulletins, kdca_replay_20261120)
  B          paper input (ILI and detection rate 1-week lag, weather as in the paper = same week)  [reproduces exp3 B]
  B_wlag     B + the four weather channels from the last completed week   (control for D_dr_wlag)
  D          ILI cut at the latest bulletin posted strictly before the Thursday issue date, as-printed values  [= exp3 D]
  D_wlag     D + last-completed-week weather                                                              [= exp3 D_wlag]
  D_dr       D + detection rate known only through the same week as ILI (bulletin prints both in one issue), carried forward
  D_dr_wlag  D_dr + last-completed-week weather   (key condition of the request)
Detection-rate values are the FluNet inputs (equal to the bulletin values, round2 check 44/44); this reproduces availability
from KDCA bulletins, not every historical FluNet release."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]; K6 = P / 'korea_six_models_20261123'
sys.path.insert(0, str(K6))
import numpy as np, pandas as pd, torch
import run_job as B
B.D.PANEL = K6 / 'inputs/kr_weekly_panel.csv'
T = B.T
from data_prep import days_since_peak
OUT = H / 'results'
FEAT = list(T.FEATURES)
ILI = ['ili', 'delta_ili', 'days_since_peak', 'ili_lag1', 'ili_lag2', 'ili_lag3']
DRF = ['detection_rate', 'detection_rate_lag1', 'detection_rate_lag2']
WEATHER = ['avg_temp', 'temp_range', 'avg_temp_lag1', 'avg_temp_lag2']
ORIGINS = pd.date_range('2024-10-28', '2025-04-07', freq='W-MON')
MODELS = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']

def derive(y):
    d = pd.DataFrame({'ili': y}); d['delta_ili'] = d.ili.diff()
    d['days_since_peak'] = days_since_peak(np.asarray(y, float))
    for l in (1, 2, 3): d[f'ili_lag{l}'] = d.ili.shift(l)
    return d

def construct():
    fold = next(f for f in T.make_folds(nested=True) if f.fold_id == 'F4')
    lag = T.TrainConfig(seq_len=16, protocol='P1b_realtime', nested_folds=True).lag_map
    vint = pd.read_csv(P / 'kdca_replay_20261120/results/ili_vintages.csv', parse_dates=['date', 'posted_date'])
    X = {}; meta = []; audit = []; fds = []
    for ai, age in enumerate(T.AGE_GROUPS):
        fd = T.FoldData(fold, age, seq_len=16, lag_map=lag); fds.append((ai, fd))
        raw = T.FoldData(fold, age, seq_len=16, lag_map={})
        dates = pd.DatetimeIndex(fd.dates)
        inds = np.array([dates.get_loc(t) for t in ORIGINS])
        base = fd.window_at(inds)
        yser = pd.Series(fd.y, index=dates)
        va = vint[vint.age_group == age].sort_values(['posted_date', 'issue'])
        jd = FEAT.index('detection_rate'); drs = pd.Series(raw.X[:, jd], index=dates)
        def wlag(x):
            w = x.copy()
            for c in WEATHER:
                j = FEAT.index(c); r = np.stack([raw.X[t - 16:t, j] for t in inds])
                w[:, :, j] = np.where(np.isfinite(r), r, fd.feat_median[j])
            return w
        def build(cut_fn, same, dr=False):
            xx = base.copy()
            for k, (t, origin) in enumerate(zip(inds, ORIGINS)):
                issue = origin + pd.Timedelta(days=3)
                vals = pd.Series(np.nan, index=dates)
                cutoff, known = cut_fn(origin, issue, same)
                vals.loc[known.index] = known.values
                need = dates[t - 28:t]; past = need[need <= cutoff]
                assert vals.loc[past].notna().all(), (age, origin)
                vals = vals.ffill(); dy = derive(vals.to_numpy())
                for c in ILI: xx[k, :, FEAT.index(c)] = dy[c].to_numpy()[t - 16:t]
                if dr:
                    dv = drs.where(dates <= cutoff).ffill()
                    dd = pd.DataFrame({'detection_rate': dv, 'detection_rate_lag1': dv.shift(1), 'detection_rate_lag2': dv.shift(2)})
                    for c in DRF:
                        if c in FEAT:
                            col = dd[c].to_numpy()[t - 16:t]; j = FEAT.index(c)
                            xx[k, :, j] = np.where(np.isfinite(col), col, fd.feat_median[j])
                assert np.isfinite(xx[k]).all()
                if not dr:
                    audit.append(dict(age_group=age, origin=str(origin.date()), boundary='same_day' if same else 'strict',
                                      latest_week=str(cutoff.date()), lag_weeks=int((origin - cutoff).days // 7)))
            return xx
        def p1b(origin, issue, same):
            c = origin - pd.Timedelta(weeks=1); return c, yser[yser.index <= c]
        def avail(origin, issue, same):
            e = va[va.posted_date.le(issue) if same else va.posted_date.lt(issue)]
            latest = e.drop_duplicates('date', keep='last').set_index('date')
            latest = latest[latest.index <= origin - pd.Timedelta(weeks=1)]
            return latest.index.max(), latest.ili
        arms = {'B': base}
        assert np.allclose(build(p1b, False), base, atol=1e-9)
        assert np.allclose(build(p1b, False, dr=True), base, atol=1e-9), 'detection-rate derivation must reproduce the paper input'
        arms['B_wlag'] = wlag(base)
        arms['D'] = build(avail, False)
        arms['D_wlag'] = wlag(arms['D'])
        arms['D_dr'] = build(avail, False, dr=True)
        arms['D_dr_wlag'] = wlag(arms['D_dr'])
        arms['D_dr_same'] = build(avail, True, dr=True)
        for arm, x in arms.items():
            X.setdefault(arm, []).append(x)
            for t, o in zip(inds, ORIGINS):
                meta.append(dict(arm=arm, age_index=ai, age_group=age, t=int(t), origin=str(o.date())))
    order = list(X)
    x = np.concatenate([np.concatenate(X[a]) for a in order])
    md = pd.DataFrame(meta); md['_o'] = md.arm.map({a: i for i, a in enumerate(order)})
    md = md.sort_values(['_o', 'age_index'], kind='stable').reset_index(drop=True)
    assert len(md) == len(x)
    return fds, x, md

def main(only):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    fds, x, md = construct(); ages = md.age_index.to_numpy()
    sel = json.loads((K6 / 'selection_locked.json').read_text())['selections']
    rows = []; repro = []
    mem = next(r['members'] for r in sel if r['model'] == only and r['fold'] == 'F4')
    for m in mem:
        folder = K6 / 'jobs' / m
        saved = torch.load(folder / 'model.pt', map_location='cpu', weights_only=False)
        job = saved['job']; s = job['spec']
        cfg = T.TrainConfig(seq_len=16, anchor=s['anchor'], protocol='P1b_realtime', nested_folds=True, lr=s['lr'], loss_name=s['loss'], pinball_q=.75)
        cfg.pretrain = s['source'] is not None
        sc = T.Scaler.__new__(T.Scaler); sc.__dict__.update(saved['scaler'])
        net, _, _ = B.build(job, cfg, saved['n_groups']); net.load_state_dict(saved['state']); net.cuda().eval()
        ys = []
        with torch.no_grad():
            for i in range(0, len(x), 128):
                xt = torch.as_tensor(sc.tx(x[i:i + 128], ages[i:i + 128]), dtype=torch.float32, device='cuda')
                at = torch.as_tensor(ages[i:i + 128], dtype=torch.long, device='cuda')
                ys.append(B.forward(net, xt, at, cfg, only == 'PP-Former').cpu().numpy())
        yh = sc.inv_y(np.concatenate(ys), ages, x); n0 = len(rows)
        for i, r in enumerate(md.itertuples(index=False)):
            fd = fds[r.age_index][1]; hi = 2 * np.max(fd.y_train)
            for h in range(1, 5):
                j = r.t + h
                rows.append(dict(arm=r.arm, model=only, member=m, age_group=r.age_group, origin=r.origin, horizon=h,
                                 date=str(pd.Timestamp(fd.dates[j]).date()), y_true=float(fd.y[j]),
                                 sd=float(np.std(fd.y_train)) + 1e-8, y_pred=float(np.clip(yh[i, h - 1], 0, hi))))
        z = pd.DataFrame([q for q in rows[n0:] if q['arm'] == 'B'])
        old = pd.read_csv(folder / 'predictions.csv'); old = old[old.split == 'test']
        mg = z.merge(old, on=['age_group', 'horizon', 'date'], suffixes=('', '_o'), validate='one_to_one')
        err = float(((mg.y_pred - mg.y_pred_o).abs() / mg.sd).max()); assert len(mg) == 672 and err < 1e-3, (m, err)
        repro.append(dict(model=only, member=m, max_sd_scaled_error=err)); print(only, m, err, flush=True)
        del net; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT / f'members_{only}.csv.gz', index=False)
    pd.DataFrame(repro).to_csv(OUT / f'repro_{only}.csv', index=False)

def combine():
    import subprocess
    for m in MODELS:
        if not (OUT / f'repro_{m}.csv').exists(): subprocess.run([sys.executable, __file__, m], check=True)
    mem = pd.concat([pd.read_csv(OUT / f'members_{m}.csv.gz') for m in MODELS])
    pd.concat([pd.read_csv(OUT / f'repro_{m}.csv') for m in MODELS]).to_csv(OUT / 'checkpoint_reproduction.csv', index=False)
    G = ['arm', 'model', 'age_group', 'origin', 'horizon', 'date']
    e = mem.groupby(G, as_index=False).agg(y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'), members=('member', 'nunique'))
    e.to_csv(OUT / 'ensemble_predictions.csv', index=False); print('COMPLETE', len(e))

if __name__ == '__main__':
    main(sys.argv[1]) if len(sys.argv) > 1 else combine()
