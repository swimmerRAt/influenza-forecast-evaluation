"""Isolated retrospective point-forecast validation; no frozen-file writes.

Run from a source snapshot produced by launch_gpu_suite.py. All jobs use the
same explicit minibatch order per phase. Never silently falls back to CPU.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.pop('INFLU_SAVE_F5', None)
HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('PP_VALIDATION_PROJECT_ROOT', HERE.parent)).resolve()
if (HERE / 'train.py').exists():
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, str(PROJECT / 'rerun_1011/src'))
import numpy as np
import pandas as pd
import torch
import train as T
import dataset as D
from dl_baselines import DLinear, VanillaPatchTST
from improve_stage2 import VARIANTS
from loss_zoo import conditions
from experiment import clean_windows

T.BASE = PROJECT / 'rerun_1011'
D.PANEL = T.BASE / 'data/panel/kr_weekly_panel.csv'
INPUT_DIR = T.BASE / 'data/panel'
EXPERIMENTS = ('legacy', 'blocked', 'noanchor', 'nopeak', 'nomulti',
               'nopre', 'dlinear', 'patchtst')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)


def make_config(smoke=False):
    cfg = T.TrainConfig(anchor=True, protocol='P1b_realtime', nested_folds=True,
                        **dict(conditions())['C_pinball75'])
    if smoke:
        cfg.pretrain_epochs = 2
        cfg.freeze_epochs = 1
        cfg.epochs = 2
    return cfg


def prepare(fold, variant, seed, experiment, cfg):
    fds = [(i, T.FoldData(fold, a, seq_len=cfg.seq_len, lag_map=cfg.lag_map))
           for i, a in enumerate(T.AGE_GROUPS)]
    X, Y, A = T.collect(fds, 'train')
    Xv, Yv, Av = T.collect(fds, 'val')
    Ykr = Y.copy()
    source = 'big' if variant in (1, 3) else 'bignh'
    d = pd.read_csv(INPUT_DIR / f'pretrain_{source}.csv', parse_dates=['date'])
    cutoff = fds[0][1].df.loc[fds[0][1].te_idx[0], 'date']
    d = d[d.date < cutoff]
    audit = []
    if experiment == 'legacy':
        Xj, Yj = T._pw(T._rescale_to_fold(d, Ykr), cfg)
    else:
        ((Xj, Yj), (Xq, Yq)), audit = clean_windows(d, cfg, Ykr)
    n_groups = len(T.AGE_GROUPS)
    if variant in (3, 4):
        n = min(len(Xj), len(X))
        sel = np.random.default_rng(seed + 991).choice(len(Xj), n, replace=False)
        X = np.concatenate([X, Xj[sel]])
        Y = np.concatenate([Y, Yj[sel]])
        A = np.concatenate([A, np.full(n, n_groups, dtype=int)])
        n_groups += 1
    sc = T.Scaler(X, Y, A, n_groups, False, True, T.FEATURES)
    if experiment == 'legacy':
        # Preserve historical mixed-finetuning reference distribution.
        Xall, Yall = T._pw(T._rescale_to_fold(d, Y), cfg)
        sp = T.Scaler(Xall, Yall, np.zeros(len(Xall), int), 1, False, True, T.FEATURES)
        perm = np.random.default_rng(seed).permutation(len(Xall))
        cut = int(.85 * len(perm))
        Xp, Yp = Xall[perm[:cut]], Yall[perm[:cut]]
        Xq, Yq = Xall[perm[cut:]], Yall[perm[cut:]]
    else:
        Xp, Yp = Xj, Yj
        sp = T.Scaler(Xp, Yp, np.zeros(len(Xp), int), 1, False, True, T.FEATURES)
    if experiment == 'noanchor':
        # Preserve reference affine statistics; only subtract/restore changes.
        sc.anchor = False
        sp.anchor = False
    arrays = (X, Y, A, Xv, Yv, Av, Xp, Yp, Xq, Yq)
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError('Non-finite training/validation inputs')
    return fds, arrays, sc, sp, audit, n_groups


def tensors(X, Y, A, scaler, cfg, high, low):
    values = (scaler.tx(X, A), scaler.ty(Y, A, X), A,
              Y >= high[A, None], Y < low[A, None])
    dtypes = (torch.float32, torch.float32, torch.long, torch.bool, torch.bool)
    return tuple(torch.as_tensor(v, dtype=t, device='cuda') for v, t in zip(values, dtypes))


def forward(model, x, age, cfg, is_pp):
    return model(T.patchify(x, cfg.patch_len, cfg.stride), age) if is_pp else model(x)


def fit(model, tr, va, cfg, epochs, lr, patience, is_pp, phase_seed,
        phase, progress_path, groups=None):
    optimizer = torch.optim.AdamW(groups or model.parameters(), lr=lr,
                                 weight_decay=cfg.weight_decay)
    generator = torch.Generator(device='cpu').manual_seed(phase_seed)
    best, state, bad = float('inf'), None, 0
    best_epoch = None
    started = time.monotonic()
    for epoch in range(epochs):
        ramp = min(1., (epoch + 1) / max(1, cfg.warmup))
        rate = lr * ramp * (0.5 * (1 + math.cos(math.pi * epoch / epochs))
                            if epoch >= cfg.warmup else 1.)
        for group in optimizer.param_groups:
            group['lr'] = rate * group.get('lr_mult', 1.)
        model.train()
        order = torch.randperm(len(tr[0]), generator=generator).to('cuda')
        for ix in order.split(cfg.batch_size):
            x, y, a, hi, lo = (v[ix] for v in tr)
            optimizer.zero_grad(set_to_none=True)
            loss = T.compute_loss(forward(model, x, a, cfg, is_pp), y, cfg, hi, lo)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss in {phase} epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        total = torch.zeros((), device='cuda')
        with torch.no_grad():
            for start in range(0, len(va[0]), cfg.batch_size):
                x, y, a = (v[start:start + cfg.batch_size] for v in va[:3])
                total += (forward(model, x, a, cfg, is_pp) - y).abs().mean() * len(x)
        score = float(total) / len(va[0])
        if not math.isfinite(score):
            raise FloatingPointError('Non-finite validation loss')
        if score < best - 1e-5:
            best, state, bad = score, copy.deepcopy(model.state_dict()), 0
            best_epoch = epoch + 1
        else:
            bad += 1
        elapsed = time.monotonic() - started
        atomic_json(progress_path, dict(phase=phase, epoch=epoch + 1, max_epochs=epochs,
                                       best_val_mae_normalized=best, seconds=elapsed))
        if epoch % 10 == 0 or bad >= patience or epoch + 1 == epochs:
            print(f'{phase} epoch={epoch+1}/{epochs} val={score:.6f} best={best:.6f} '
                  f'seconds={elapsed:.1f}', flush=True)
        if bad >= patience:
            break
    model.load_state_dict(state)
    return dict(phase=phase, epochs=epoch + 1, selected_epoch=best_epoch, best_val_mae_normalized=best,
                seconds=time.monotonic() - started)


def run_job(job, run_dir, smoke=False):
    global INPUT_DIR
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback disabled')
    INPUT_DIR = Path(run_dir) / 'inputs'
    D.PANEL = INPUT_DIR / 'kr_weekly_panel.csv'
    manifest = json.loads((Path(run_dir)/'manifest.json').read_text())
    for name, expected in manifest['input_snapshot_hashes'].items():
        if digest(INPUT_DIR/name) != expected:
            raise ValueError(f'Input snapshot changed: {name}')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    seed, variant, ex = job['seed'], job['variant'], job['experiment']
    torch.manual_seed(seed)
    np.random.seed(seed)
    fold = next(f for f in T.make_folds(nested=True) if f.fold_id == job['fold'])
    cfg = make_config(smoke)
    out = Path(run_dir) / ('smoke' if smoke else 'jobs') / job['id']
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        print('ALREADY COMPLETE', job['id'], flush=True)
        return
    start = time.monotonic()
    fds, arrays, sc, sp, audit, n_groups = prepare(fold, variant, seed, ex, cfg)
    X, Y, A, Xv, Yv, Av, Xp, Yp, Xq, Yq = arrays
    if audit:
        pd.DataFrame(audit).to_csv(out / 'split_audit.csv', index=False)
    ab = dict(VARIANTS[f'cj_A{variant}'][1])
    ab['use_revin'] = False
    if ex == 'nopeak':
        ab.update(use_peak_preserving_pool=False, peak_residual_weight=0.)
    if ex == 'nomulti':
        ab['use_multiscale_cnn'] = False
    is_pp = ex not in ('dlinear', 'patchtst')
    if is_pp:
        model, mc = T.build_model(cfg, ab, n_groups, T.FEATURES)
        backbone = [m for m in (model.cross_var, model.embed, model.mixer, model.encoder)
                    if m is not None]
    elif ex == 'dlinear':
        model = DLinear(cfg.seq_len, cfg.pred_len, c_in=len(T.FEATURES)).cuda()
        backbone, mc = [], None
    else:
        model = VanillaPatchTST(cfg.seq_len, cfg.pred_len, c_in=len(T.FEATURES),
                               dropout=.3).cuda()
        backbone, mc = [model.embed, model.enc], None
    # The model is initialized before training; minibatch RNG is independent
    # of architecture-specific initialization/dropout RNG consumption.
    hi = np.array([np.quantile(Y[A == a], cfg.peak_area_threshold) for a in range(n_groups)])
    lo = np.array([np.quantile(Y[A == a], .5) for a in range(n_groups)])
    train = tensors(X, Y, A, sc, cfg, hi, lo)
    valid = tensors(Xv, Yv, Av, sc, cfg, hi, lo)
    phases = []
    progress = out / 'progress.json'
    print('START', job, 'device', torch.cuda.get_device_name(0),
          'windows', len(X), len(Xv), len(Xp), len(Xq), flush=True)
    if ex != 'nopre':
        phi, plo = np.array([np.quantile(Yp, cfg.peak_area_threshold)]), np.array([np.quantile(Yp, .5)])
        ptr = tensors(Xp, Yp, np.zeros(len(Xp), int), sp, cfg, phi, plo)
        pva = tensors(Xq, Yq, np.zeros(len(Xq), int), sp, cfg, phi, plo)
        phases.append(fit(model, ptr, pva, cfg, cfg.pretrain_epochs, cfg.pretrain_lr,
                          25, is_pp, seed + 1000, 'pretrain', progress))
        del ptr, pva
    # Hold adaptation schedule fixed even for the no-pretraining ablation.
    for m in backbone:
        for p in m.parameters():
            p.requires_grad = False
    phases.append(fit(model, train, valid, cfg, cfg.freeze_epochs, cfg.lr,
                      cfg.freeze_epochs, is_pp, seed + 2000, 'adapt', progress))
    for m in backbone:
        for p in m.parameters():
            p.requires_grad = True
    ids = {id(p) for m in backbone for p in m.parameters()}
    groups = None
    if ids:
        groups = [dict(params=[p for p in model.parameters() if id(p) in ids], lr_mult=cfg.backbone_lr_mult),
                  dict(params=[p for p in model.parameters() if id(p) not in ids], lr_mult=1.)]
    phases.append(fit(model, train, valid, cfg, cfg.epochs, cfg.lr, cfg.patience,
                      is_pp, seed + 3000, 'finetune', progress, groups))
    model.eval()
    rows = []
    for split in ('val', 'cal', 'test'):
        for ai, fd in fds:
            for h in range(1, 5):
                origins, targets = fd.test_targets(h, split)
                if not len(origins):
                    continue
                xx = fd.window_at(origins)
                aa = np.full(len(xx), ai, int)
                preds = []
                with torch.no_grad():
                    for pos in range(0, len(xx), 256):
                        xt = torch.as_tensor(sc.tx(xx[pos:pos+256], aa[pos:pos+256]), dtype=torch.float32, device='cuda')
                        at = torch.as_tensor(aa[pos:pos+256], dtype=torch.long, device='cuda')
                        preds.append(forward(model, xt, at, cfg, is_pp).cpu().numpy())
                yy = np.clip(sc.inv_y(np.concatenate(preds), aa, xx)[:, h-1],
                             0, cfg.clip_mult * np.max(fd.y_train))
                rows.extend(dict(fold=fold.fold_id, split=split, age_group=fd.age,
                                 horizon=h, date=str(pd.Timestamp(fd.dates[j]).date()),
                                 origin=str(pd.Timestamp(fd.dates[t]).date()),
                                 y_true=float(fd.y[j]), y_pred=float(p),
                                 sd=float(np.std(fd.y_train)) + 1e-8, high_threshold=fd.high_threshold,
                                 seed=seed, variant=variant, experiment=ex)
                            for t, j, p in zip(origins, targets, yy))
    df = pd.DataFrame(rows)
    if not np.isfinite(df[['y_true', 'y_pred', 'sd']]).all().all() or (df.sd <= 0).any():
        raise ValueError('Invalid predictions or scaling')
    if df.duplicated(['split', 'age_group', 'horizon', 'date']).any():
        raise ValueError('Duplicate scoring key')
    df.to_csv(out / 'predictions.csv.tmp', index=False)
    (out / 'predictions.csv.tmp').replace(out / 'predictions.csv')
    torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()},
                    scaler=sc, config=vars(cfg), model_config=mc, ablation=ab, job=job),
               out / 'model.pt.tmp')
    (out / 'model.pt.tmp').replace(out / 'model.pt')
    atomic_json(out / 'complete.json', dict(job=job, smoke=smoke, phases=phases,
                seconds=time.monotonic()-start, parameters=sum(p.numel() for p in model.parameters()),
                peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20,
                rows=len(df), features=list(T.FEATURES), torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0), config=vars(cfg), ablation=ab,
                hashes={f: digest(out/f) for f in ('predictions.csv', 'model.pt')},
                scope='retrospective point forecasts; not independent superiority or prospective validation'))
    print('DONE', job['id'], time.monotonic()-start, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--job', required=True)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    manifest = json.loads((Path(args.run_dir)/'manifest.json').read_text())
    job = next(j for j in manifest['jobs'] if j['id'] == args.job)
    run_job(job, args.run_dir, args.smoke)
