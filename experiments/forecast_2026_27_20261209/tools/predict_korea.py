"""2026-27 Korean forecasts of all seven paper models with their locked F5 ensembles (no retraining).

Models: korea_six_models_20261123 selection_locked.json, F5 ensemble of each of the 6 models, saved scalers.
Input: data/kr_weekly_panel_ext.csv (paper panel + new weeks, built by build_korea_panel.py).
Fold: F5 train/val/cal seasons unchanged (so training statistics, medians and output caps are
identical to the paper); only the evaluated season is set to 2026 (2026-27).
Outputs
  results/korea_retro.csv    : every 2026-27 origin whose 1-4-week target is already observed
  results/korea_forward.csv  : forecasts from the newest origin (targets not yet observed)
  results/korea_repro_check.json : the same loop on the paper F5 test split vs archived predictions
Inference follows model.zip run.py predict_member (P1b lags, window_at, inv_y, clip 0..2*max(train)).
"""
import copy, importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd

W = Path(__file__).resolve().parents[1]
KS = W.parent / 'korea_six_models_20261123'
sys.path.insert(0, str(KS))
spec = importlib.util.spec_from_file_location('kr_run_job', KS / 'run_job.py')
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
T, D, torch = r.T, r.D, r.torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
T.DEVICE = DEVICE
MODELS = ['PP-Former', 'PatchTST', 'TimeBridge', 'TimeMixer', 'ModernTCN', 'iTransformer']
SEL = {s['model']: s for s in json.loads((KS / 'selection_locked.json').read_text())['selections'] if s['fold'] == 'F5'}


def use_panel(path):
    D.PANEL = Path(path); D._panel_cache = None


def load_member(member):
    saved = torch.load(KS / 'jobs' / member / 'model.pt', map_location='cpu', weights_only=False)
    job, cfg = saved['job'], T.TrainConfig(**saved['config'])
    scaler = T.Scaler.__new__(T.Scaler); scaler.__dict__.update(saved['scaler'])
    model = r.build(job, cfg, saved['n_groups'])[0]
    model.load_state_dict(saved['state']); model.to(DEVICE).eval()
    model.is_pp = job['model'] == 'PP-Former'
    return job, cfg, scaler, model


def run(model, cfg, scaler, fd, ai, origins):
    xx = fd.window_at(origins)
    aa = np.full(len(xx), ai, dtype=int)
    with torch.no_grad():
        xt = torch.as_tensor(scaler.tx(xx, aa), dtype=torch.float32, device=DEVICE)
        at = torch.as_tensor(aa, dtype=torch.long, device=DEVICE)
        pred = r.forward(model, xt, at, cfg, model.is_pp).cpu().numpy()
    return np.clip(scaler.inv_y(pred, aa, xx), 0, 2 * np.max(fd.y_train))   # (N, 4) in ILI units


def fold_with_test(season):
    f5 = next(f for f in T.make_folds(nested=True) if f.fold_id == 'F5')
    f = copy.copy(f5); f.test_season = season
    return f5, f


def predict(fold, member_objs, mode):
    rows = []
    for ai, age in enumerate(T.AGE_GROUPS):
        fd = T.FoldData(fold, age, seq_len=16, lag_map=member_objs[0][1].lag_map)
        if mode == 'forward':
            t = len(fd.y) - 1                                   # newest week (ILI not yet published)
            preds = np.mean([run(m, c, s, fd, ai, np.array([t])) for _, c, s, m in member_objs], axis=0)[0]
            for h in range(1, 5):
                rows.append(dict(age_group=age, horizon=h, origin=str(pd.Timestamp(fd.dates[t]).date()),
                                 date=str((pd.Timestamp(fd.dates[t]) + pd.Timedelta(weeks=h)).date()),
                                 last_available_ili=float(fd.y[t - 1]), y_pred=float(preds[h - 1]),
                                 sd=float(np.std(fd.y_train)) + 1e-8))
            continue
        for h in range(1, 5):
            origins, targets = fd.test_targets(h, split='test')
            if len(origins) == 0:
                continue
            per = [run(m, c, s, fd, ai, origins)[:, h - 1] for _, c, s, m in member_objs]
            for k, (o, j) in enumerate(zip(origins, targets)):
                rows.append(dict(age_group=age, horizon=h, origin=str(pd.Timestamp(fd.dates[o]).date()),
                                 date=str(pd.Timestamp(fd.dates[j]).date()), y_true=float(fd.y[j]),
                                 y_pred=float(np.mean([p[k] for p in per])), sd=float(np.std(fd.y_train)) + 1e-8,
                                 **{f'member{i}': float(p[k]) for i, p in enumerate(per)}))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    (W / 'results').mkdir(exist_ok=True)
    f5, f26 = fold_with_test(2026)
    arch_all = pd.read_csv(KS / 'summary/test_predictions.csv')
    # Each official implementation ships its own top-level 'layers' package, so models run in
    # separate processes (as in the original experiment): predict_korea.py <model> ..., then combine.
    import subprocess
    if len(sys.argv) == 1:
        for name in MODELS:
            subprocess.run([sys.executable, __file__, name], check=True)
        parts = W / 'results/parts'
        checks = {n: json.loads((parts / f'korea_check_{n}.json').read_text()) for n in MODELS}
        (W / 'results/korea_repro_check.json').write_text(json.dumps(dict(device=DEVICE, models=checks), indent=1))
        retro = pd.concat([pd.read_csv(parts / f'korea_retro_{n}.csv') for n in MODELS])
        retro.to_csv(W / 'results/korea_retro.csv', index=False)
        fwd = pd.concat([pd.read_csv(parts / f'korea_forward_{n}.csv') for n in MODELS])
        fwd.to_csv(W / 'results/korea_forward.csv', index=False)
        print(fwd[fwd.age_group == '7-12'].pivot_table(index='model', columns='horizon', values='y_pred').round(1))
        sys.exit()
    parts = W / 'results/parts'; parts.mkdir(parents=True, exist_ok=True)
    checks, R, FW = {}, [], []
    for name in sys.argv[1:]:
        members = [load_member(m) for m in SEL[name]['members']]
        # 1) reproduction check on the paper F5 test split with the paper panel
        use_panel(KS / 'inputs/kr_weekly_panel.csv')
        rep = predict(f5, members, 'retro')
        arch = arch_all[(arch_all.model == name) & (arch_all.fold == 'F5')]
        m = rep.merge(arch, on=['age_group', 'horizon', 'date'], suffixes=('', '_paper'))
        checks[name] = dict(members=len(members), rows=len(rep), matched=len(m), paper_rows=len(arch),
                            max_abs_diff_in_sd=float(((m.y_pred - m.y_pred_paper).abs() / m.sd).max()),
                            smae_rerun=float((((m.y_pred - m.y_true).abs() / m.sd).groupby([m.age_group, m.horizon]).mean()).mean()),
                            smae_paper=float((((m.y_pred_paper - m.y_true).abs() / m.sd).groupby([m.age_group, m.horizon]).mean()).mean()))
        assert len(m) == len(arch) == len(rep), checks[name]
        # 2) 2026-27 with the extended panel
        use_panel(W / 'data/kr_weekly_panel_ext.csv')
        R.append(predict(f26, members, 'retro').assign(model=name))
        FW.append(predict(f26, members, 'forward').assign(model=name))
        print(name, {k: round(v, 5) if isinstance(v, float) else v for k, v in checks[name].items()}, flush=True)
        (parts / f'korea_check_{name}.json').write_text(json.dumps(checks[name], indent=1))
        x = R[-1]; x[['model'] + [c for c in x.columns if c != 'model' and not c.startswith('member')]].to_csv(parts / f'korea_retro_{name}.csv', index=False)
        x = FW[-1]; x[['model'] + [c for c in x.columns if c != 'model']].to_csv(parts / f'korea_forward_{name}.csv', index=False)
