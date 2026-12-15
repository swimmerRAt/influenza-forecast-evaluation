"""Inference only: recover calibration forecasts from locked Table V weights."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('L3_DEVICE', 'cuda')
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'l3_selection_20261202'))
import run as R

def main():
    T, D = R.imports()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    lockpath = R.HERE/'models/PP-Former/selection_locked.json'
    lock = json.loads(lockpath.read_text())
    reference = pd.read_csv(R.HERE/'models/PP-Former/test_predictions.csv')
    reference = reference[reference['mode'].eq('local')]
    rows, checks = [], []
    inputs = {str(lockpath.relative_to(ROOT)): R.sha(lockpath)}
    for fold in T.make_folds(nested=True):
        f = fold.fold_id
        c = lock['local'][f]
        p = R.SOURCE/'jobs'/f'PP-Former_{f}_{c}_s0'
        meta = json.loads((p/'complete.json').read_text())
        for name, digest in meta['hashes'].items():
            assert R.sha(p/name) == digest
            inputs[str((p/name).relative_to(ROOT))] = digest
        saved = torch.load(p/'model.pt', map_location='cpu', weights_only=False)
        cfg = T.TrainConfig(**saved['config'])
        sc = T.Scaler.__new__(T.Scaler)
        sc.__dict__.update(saved['scaler'])
        net, _ = T.build_model(cfg, saved['modelconfig'], saved['n_groups'], T.FEATURES)
        net.load_state_dict(saved['state'])
        net.eval()
        block = []
        for ai, age in enumerate(T.AGE_GROUPS):
            fd = T.FoldData(fold, age, seq_len=16, lag_map=cfg.lag_map)
            for split in ('val', 'cal', 'test'):
                for h in range(1, 5):
                    origins, targets = fd.test_targets(h, split)
                    xx = fd.window_at(origins)
                    aa = np.full(len(xx), ai, int)
                    ys = []
                    with torch.no_grad():
                        for i in range(0, len(xx), 128):
                            x = torch.as_tensor(sc.tx(xx[i:i+128], aa[i:i+128]), dtype=torch.float32, device=T.DEVICE)
                            a = torch.as_tensor(aa[i:i+128], dtype=torch.long, device=T.DEVICE)
                            ys.append(net(T.patchify(x, cfg.patch_len, cfg.stride), a).cpu().numpy())
                    pp = np.clip(sc.inv_y(np.concatenate(ys), aa, xx)[:, h-1], 0, 2*np.max(fd.y_train))
                    block.extend(dict(fold=f, split=split, age_group=age, horizon=h,
                        date=str(pd.Timestamp(fd.dates[j]).date()), y_true=float(fd.y[j]),
                        y_pred=float(v), sd=float(np.std(fd.y_train))+1e-8, candidate=c)
                        for j, v in zip(targets, pp))
        d = pd.DataFrame(block)
        v = R.sorted_frame(d[d.split.eq('val')])
        orig = R.sorted_frame(pd.read_csv(p/'validation.csv'))
        R.same_reference(v, orig)
        delta = float(np.max(np.abs(v.y_pred-orig.y_pred)))
        assert delta < 1e-3 and abs(R.score(v)-R.score(orig)) < 1e-5
        te = R.sorted_frame(d[d.split.eq('test')])
        origte = R.sorted_frame(reference[reference.fold.eq(f)])
        R.same_reference(te, origte)
        delta_te = float(np.max(np.abs(te.y_pred-origte.y_pred)))
        assert delta_te < 1e-3
        checks.append(dict(fold=f, candidate=c, validation_max_abs=delta, test_max_abs=delta_te))
        rows.append(d)
        print(f, c, checks[-1], flush=True)
    pd.concat(rows, ignore_index=True).to_csv(HERE/'latest_pp_replayed_predictions.csv', index=False)
    R.dump(HERE/'replay_checks.json', dict(passed=True, new_training=False, device=T.DEVICE,
        checks=checks, inputs=inputs, code_sha256=R.sha(__file__)))

if __name__ == '__main__':
    main()
