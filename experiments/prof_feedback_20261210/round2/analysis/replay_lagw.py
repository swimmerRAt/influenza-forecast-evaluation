"""Round 2: Exp 3 replay re-run with the LAGGED-WEATHER full re-run models (round2/gpu/arms/lagw_pretrain, F4 selection from
analysis/results/lagw_selection_locked.json). The protocol lag map is (ILI 1, detection 1, weather 1) in every arm, so the weather
channels always come from the last completed week. Original description follows.
Exp 3 (feedback 6), Korea: replay the paper's locked F4 ensembles (6 models) on inputs restricted to
KDCA bulletins actually posted before each issue time (Thursday 18:00 KST), using the archived bulletin
values (kdca_replay_20261120: 44 official PDFs, 2024-W24..2025-W15). Cohort: 24 origins 2024-10-28..2025-04-07,
7 ages x 4 horizons = 672 points, F4 of the paper split. No retraining, no tuning.
Arms
  B        paper input: every ILI-family feature lagged exactly 1 week (common 1-week delay assumption)
  B_check  B rebuilt from the derivation code (must equal B -> validates the reconstruction)
  C        ILI known only through the latest week whose bulletin was posted strictly before the issue date,
           using final (current panel) values; later weeks carried forward
  D        as C but with the values as printed in that bulletin (first-release / as-of vintage)
  C_same, D_same  bulletins posted on the issue date are also allowed (optimistic bound)
  D_wlag   D + the four weather channels from the last completed week (fixes the known weather timing issue)
Arm A (no reporting delay) uses the P0-trained L2 models (PP-Former, PatchTST) of matched_protocol_20261205.
Round 2 variant (FluNet timing check): the KDCA bulletin prints the week's influenza detection rate in the same issue as ILI
(44/44 issues; values equal the FluNet input). Added arms give the detection-rate family the same real cutoff as ILI:
  D_dr       D + detection rate known only through the same latest week as ILI (carried forward), FluNet values (no revisions)
  D_dr_same  same with bulletins posted on the issue date allowed
  D_dr_wlag  D_dr + weather from the last completed week"""
import json, sys, os
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]; K6 = P / 'korea_six_models_20261123'
sys.path.insert(0, str(K6))
import numpy as np, pandas as pd, torch
import run_job as B
import protocol as PR
PR.lag_map_of = lambda name: PR._lag_map(1, 1, 1)
LW = P / 'prof_feedback_20261210/round2/gpu/arms/lagw_pretrain/jobs'
B.D.PANEL = K6 / 'inputs/kr_weekly_panel.csv'
T = B.T
from data_prep import days_since_peak
OUT = H / 'results_lagw'; OUT.mkdir(exist_ok=True)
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
        raw = T.FoldData(fold, age, seq_len=16, lag_map={})          # unlagged features (for weather shift)
        dates = pd.DatetimeIndex(fd.dates)
        inds = np.array([dates.get_loc(t) for t in ORIGINS])
        for h in range(1, 5): assert set(inds) <= set(fd.test_targets(h)[0])
        base = fd.window_at(inds)
        arms = {'B': base}
        yser = pd.Series(fd.y, index=dates)
        va = vint[vint.age_group == age].sort_values(['posted_date', 'issue'])
        # B_check: cutoff = origin - 1 week, panel values
        jd = FEAT.index('detection_rate'); drs = pd.Series(raw.X[:, jd], index=dates)
        def build(cut_fn, values_fn, same, dr=False, src=None):
            xx = (base if src is None else src).copy()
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
                if values_fn == 'audit':
                    audit.append(dict(age_group=age, origin=str(origin.date()), boundary='same_day' if same else 'strict',
                                      latest_week=str(cutoff.date()), lag_weeks=int((origin - cutoff).days // 7)))
            return xx
        def p1b(origin, issue, same):
            c = origin - pd.Timedelta(weeks=1); return c, yser[yser.index <= c]
        def avail(origin, issue, same, vintage):
            e = va[va.posted_date.le(issue) if same else va.posted_date.lt(issue)]
            latest = e.drop_duplicates('date', keep='last').set_index('date')
            latest = latest[latest.index <= origin - pd.Timedelta(weeks=1)]
            c = latest.index.max()
            return c, (latest.ili if vintage else yser[yser.index <= c])
        arms['B_check'] = build(p1b, None, False)
        arms['B_dr_check'] = build(p1b, None, False, dr=True)
        arms['D'] = build(lambda o, i, s: avail(o, i, s, True), None, False)
        arms['D_dr'] = build(lambda o, i, s: avail(o, i, s, True), None, False, dr=True)
        arms['D_dr_same'] = build(lambda o, i, s: avail(o, i, s, True), None, True, dr=True)
        assert np.allclose(arms['B_check'], base, atol=1e-9), 'derivation does not reproduce paper input'
        assert np.allclose(arms['B_dr_check'], base, atol=1e-9), 'detection-rate derivation does not reproduce paper input'
        for arm, x in arms.items():
            X.setdefault(arm, []).append(x)
            for t, o in zip(inds, ORIGINS):
                meta.append(dict(arm=arm, age_index=ai, age_group=age, t=int(t), origin=str(o.date())))
    pass
    order = list(X)
    x = np.concatenate([np.concatenate(X[a]) for a in order])
    md = pd.DataFrame(meta); md['_o'] = md.arm.map({a: i for i, a in enumerate(order)})
    md = md.sort_values(['_o', 'age_index'], kind='stable').reset_index(drop=True)
    assert len(md) == len(x)
    return fds, x, md

def main(only):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    fds, x, md = construct()
    ages = md.age_index.to_numpy()
    sel = json.loads((H.parent / 'analysis/results/lagw_selection_locked.json').read_text())
    rows = []; repro = []
    for model in [only]:
        mem = next(r['members'] for r in sel if r['model'] == model and r['fold'] == 'F4')
        for m in mem:
            folder = LW / m
            saved = torch.load(folder / 'model.pt', map_location='cpu', weights_only=False)
            job = saved['job']; s = job['spec']
            cfg = T.TrainConfig(seq_len=16, anchor=s['anchor'], protocol='P1b_realtime', nested_folds=True, lr=s['lr'], loss_name=s['loss'], pinball_q=.75)
            cfg.pretrain = s['source'] is not None
            sc = T.Scaler.__new__(T.Scaler); sc.__dict__.update(saved['scaler'])
            net, _, _ = B.build(job, cfg, saved['n_groups']); net.load_state_dict(saved['state']); net.cuda().eval()
            is_pp = model == 'PP-Former'; ys = []
            with torch.no_grad():
                for i in range(0, len(x), 128):
                    xt = torch.as_tensor(sc.tx(x[i:i + 128], ages[i:i + 128]), dtype=torch.float32, device='cuda')
                    at = torch.as_tensor(ages[i:i + 128], dtype=torch.long, device='cuda')
                    ys.append(B.forward(net, xt, at, cfg, is_pp).cpu().numpy())
            yh = sc.inv_y(np.concatenate(ys), ages, x)
            for i, r in enumerate(md.itertuples(index=False)):
                fd = fds[r.age_index][1]; hi = 2 * np.max(fd.y_train)
                for h in range(1, 5):
                    j = r.t + h
                    rows.append(dict(arm=r.arm, model=model, member=m, age_group=r.age_group, origin=r.origin, horizon=h,
                                     date=str(pd.Timestamp(fd.dates[j]).date()), y_true=float(fd.y[j]),
                                     sd=float(np.std(fd.y_train)) + 1e-8, y_pred=float(np.clip(yh[i, h - 1], 0, hi))))
            z = pd.DataFrame([q for q in rows[-len(md) * 4:] if q['arm'] == 'B'])
            old = pd.read_csv(folder / 'predictions.csv'); old = old[old.split == 'test']
            mg = z.merge(old, on=['age_group', 'horizon', 'date'], suffixes=('', '_o'), validate='one_to_one')
            err = float(((mg.y_pred - mg.y_pred_o).abs() / mg.sd).max()); assert len(mg) == 672
            repro.append(dict(model=model, member=m, max_sd_scaled_error=err)); print(model, m, err, flush=True)
            assert err < 1e-3, (m, err)
            del net; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT / f'members_{only}.csv.gz', index=False)
    pd.DataFrame(repro).to_csv(OUT / f'repro_{only}.csv', index=False)

def combine():
    import subprocess
    for m in MODELS:
        if not (OUT / f'repro_{m}.csv').exists():
            subprocess.run([sys.executable, __file__, m], check=True)
    mem = pd.concat([pd.read_csv(OUT / f'members_{m}.csv.gz') for m in MODELS])
    pd.concat([pd.read_csv(OUT / f'repro_{m}.csv') for m in MODELS]).to_csv(OUT / 'checkpoint_reproduction.csv', index=False)
    G = ['arm', 'model', 'age_group', 'origin', 'horizon', 'date']
    e = mem.groupby(G, as_index=False).agg(y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'), members=('member', 'nunique'))
    e.to_csv(OUT / 'ensemble_predictions.csv', index=False); print('COMPLETE', len(e))

if __name__ == '__main__':
    main(sys.argv[1]) if len(sys.argv) > 1 else combine()
