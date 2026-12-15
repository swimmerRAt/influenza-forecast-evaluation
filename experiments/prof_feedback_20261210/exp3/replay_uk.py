"""Exp 3, England: replay the locked UK ensembles (6 models, external_six_models_20261123) with RCGP ILI inputs
restricted to UKHSA weekly reports actually released by each issue date (origin Monday + 3 days = report Thursday).
Arms: B paper (1-week lag), B_check, C (availability, final values), D (availability, first-release/as-of values),
C_same/D_same (reports released on the issue Thursday allowed). Test origins 2024-08 .. 2026-08 (2 seasons)."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[1]; EX = P / 'external_six_models_20261123'
sys.path.insert(0, str(EX))
import numpy as np, pandas as pd, torch
import run_job as B
from data_prep import days_since_peak
OUT = H / 'results'; T = B.T
ILI = ['ili', 'delta_ili', 'days_since_peak', 'ili_lag1', 'ili_lag2', 'ili_lag3']

def derive(y):
    d = pd.DataFrame({'ili': y}); d['delta_ili'] = d.ili.diff()
    d['days_since_peak'] = days_since_peak(np.asarray(y, float))
    for l in (1, 2, 3): d[f'ili_lag{l}'] = d.ili.shift(l)
    return d

def construct():
    B.configure_target('UK'); FEAT = list(B.FEATURES)
    fold = T.make_folds(nested=True)[0]
    lag = T.TrainConfig(seq_len=16, protocol='P1b_realtime', nested_folds=True).lag_map
    fd = T.FoldData(fold, 'total', seq_len=16, lag_map=lag)
    dates = pd.DatetimeIndex(fd.dates); y = pd.Series(fd.y, index=dates)
    inds = sorted(set().union(*[set(fd.test_targets(h)[0]) for h in range(1, 5)]))
    inds = np.array(inds); base = fd.window_at(inds)
    v = pd.read_csv(OUT / 'uk_vintages.csv', parse_dates=['release_date', 'date']).sort_values(['release_date', 'file'])
    arms = {'B': base}; audit = []
    def build(mode, same, vintage):
        xx = base.copy()
        for k, t in enumerate(inds):
            origin = dates[t]; issue = origin + pd.Timedelta(days=3)
            if mode == 'p1b':
                cutoff = origin - pd.Timedelta(weeks=1); known = y[y.index <= cutoff]
            else:
                e = v[v.release_date.le(issue) if same else v.release_date.lt(issue)]
                last = e[e.release_date == e.release_date.max()]
                latest = last.set_index('date').ili
                latest = latest[latest.index <= origin - pd.Timedelta(weeks=1)]
                cutoff = latest.index.max()
                if vintage:
                    # as-of value: for each week, value in the latest eligible report containing that week
                    known = e[e.date <= cutoff].drop_duplicates('date', keep='last').set_index('date').ili
                else:
                    known = y[y.index <= cutoff]
                if vintage is False:
                    audit.append(dict(origin=str(origin.date()), boundary='same_day' if same else 'strict',
                                      latest_week=str(cutoff.date()), lag_weeks=int((origin - cutoff).days // 7),
                                      report=str(last.release_date.iloc[0].date())))
            vals = pd.Series(np.nan, index=dates); kn = known[known.index.isin(dates)]
            vals.loc[kn.index] = kn.values
            need = dates[t - 28:t]; past = need[need <= cutoff]
            miss = vals.loc[past].isna()
            if miss.any():   # history weeks never printed in an eligible report -> final value (flagged)
                vals.loc[past[miss.values]] = y.loc[past[miss.values]].values
            vals = vals.ffill(); dy = derive(vals.to_numpy())
            for c in ILI: xx[k, :, FEAT.index(c)] = dy[c].to_numpy()[t - 16:t]
            assert np.isfinite(xx[k]).all()
        return xx
    arms['B_check'] = build('p1b', False, None)
    assert np.allclose(arms['B_check'], base, atol=1e-9)
    for same in (False, True):
        s = '_same' if same else ''
        arms['C' + s] = build('avail', same, False); arms['D' + s] = build('avail', same, True)
    pd.DataFrame(audit).to_csv(OUT / 'uk_origin_availability.csv', index=False)
    order = list(arms); x = np.concatenate([arms[a] for a in order])
    md = pd.DataFrame([dict(arm=a, t=int(t), origin=str(dates[t].date())) for a in order for t in inds])
    return fd, x, md

def main():
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    fd, x, md = construct(); ages = np.zeros(len(x), int)
    sel = json.loads((EX / 'selection_locked.json').read_text()); sel = sel['selections'] if isinstance(sel, dict) else sel
    model = sys.argv[1]; rows = []; repro = []
    mem = next(r['members'] for r in sel if r['model'] == model and r['fold'] == 'UK')
    for m in mem:
        folder = EX / 'jobs' / m
        saved = torch.load(folder / 'model.pt', map_location='cpu', weights_only=False); job = saved['job']; s = job['spec']
        cfg = T.TrainConfig(seq_len=16, anchor=s['anchor'], protocol='P1b_realtime', nested_folds=True, lr=s['lr'], loss_name=s['loss'], pinball_q=.75)
        cfg.pretrain = s['source'] is not None
        sc = T.Scaler.__new__(T.Scaler); sc.__dict__.update(saved['scaler'])
        net, _, _ = B.build(job, cfg, saved['n_groups']); net.load_state_dict(saved['state']); net.cuda().eval(); ys = []
        with torch.no_grad():
            for i in range(0, len(x), 128):
                xt = torch.as_tensor(sc.tx(x[i:i + 128], ages[i:i + 128]), dtype=torch.float32, device='cuda')
                at = torch.as_tensor(ages[i:i + 128], dtype=torch.long, device='cuda')
                ys.append(B.forward(net, xt, at, cfg, model == 'PP-Former').cpu().numpy())
        yh = sc.inv_y(np.concatenate(ys), ages, x); hi = 2 * np.max(fd.y_train)
        for i, r in enumerate(md.itertuples(index=False)):
            for h in range(1, 5):
                j = r.t + h
                if j >= len(fd.y) or not (fd.valid[j] and fd.season[j] in (2024, 2025)): continue
                rows.append(dict(arm=r.arm, model=model, member=m, origin=r.origin, horizon=h, date=str(pd.Timestamp(fd.dates[j]).date()),
                                 season=int(fd.season[j]), y_true=float(fd.y[j]), sd=float(np.std(fd.y_train)) + 1e-8,
                                 y_pred=float(np.clip(yh[i, h - 1], 0, hi))))
        z = pd.DataFrame([q for q in rows if q['member'] == m and q['arm'] == 'B'])
        old = pd.read_csv(folder / 'predictions.csv'); old = old[old.split == 'test']
        mg = z.merge(old, on=['horizon', 'date'], suffixes=('', '_o'), validate='one_to_one')
        err = float(((mg.y_pred - mg.y_pred_o).abs() / mg.sd).max()); print(m, len(mg), len(old), err, flush=True)
        assert len(mg) == len(old) and err < 1e-3
        repro.append(dict(model=model, member=m, max_sd_scaled_error=err, points=len(mg)))
    pd.DataFrame(rows).to_csv(OUT / f'uk_members_{model}.csv.gz', index=False)
    pd.DataFrame(repro).to_csv(OUT / f'uk_repro_{model}.csv', index=False)

if __name__ == '__main__':
    if len(sys.argv) > 1: main()
    else:
        import subprocess
        for m in ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']:
            if not (OUT / f'uk_repro_{m}.csv').exists(): subprocess.run([sys.executable, __file__, m], check=True)
        mem = pd.concat([pd.read_csv(OUT / f'uk_members_{m}.csv.gz') for m in ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']])
        G = ['arm', 'model', 'origin', 'horizon', 'date', 'season']
        e = mem.groupby(G, as_index=False).agg(y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'), members=('member', 'nunique'))
        e.to_csv(OUT / 'uk_ensemble_predictions.csv', index=False); print('COMPLETE', len(e))
