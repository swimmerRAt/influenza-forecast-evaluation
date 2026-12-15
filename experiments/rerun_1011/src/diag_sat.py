"""임베딩 tanh 포화 진단 (2026-10-10). 현행 구성(d3_nocross, A_mse) 한 시드를 폴드별로 학습해
(1) ScaledTanh 앞단 |α·x| > 2 비율을 창 종류별로 재고
(2) 입력 ILI 계열을 s 배(1.3, 1.6) 했을 때 예측 변화량(예측 − 마지막 발표값)이 s 배로 따라가는지 본다.
진단 전용이며 구성 선택에 쓰지 않는다.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).parent))
import train as T
from train import TrainConfig, RES, DEVICE
from dataset import FoldData, AGE_GROUPS
from splits import make_folds
from models import patchify, ScaledTanh
from improve_stage2 import VARIANTS
from loss_zoo import conditions

CAP = {}
_orig_build = T.build_model


def _capture(*a, **k):
    m, mc = _orig_build(*a, **k)
    CAP["model"] = m
    return m, mc


T.build_model = _capture


def train_one(fold_id, seed=0, variant="d3_nocross"):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[variant]
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra, "_name": variant}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    tcfg = TrainConfig(**{**tkw, **t_extra, "protocol": "P1b_realtime", "nested_folds": True,
                          **dict(conditions())["A_mse"]})
    fold = [f for f in make_folds(nested=True) if f.fold_id == fold_id][0]
    T._run_fold_impl(fold, tcfg, ablation, seed, splits=())
    model = CAP["model"].eval()
    fds = [(i, FoldData(fold, a, seq_len=tcfg.seq_len, max_h=tcfg.pred_len, lag_map=tcfg.lag_map))
           for i, a in enumerate(AGE_GROUPS)]
    Xtr, Ytr, Atr = T.collect(fds, "train")
    sc = T.Scaler(Xtr, Ytr, Atr, len(AGE_GROUPS), tcfg.log_target, tcfg.anchor, T.FEATURES)
    return model, sc, fds, tcfg


def pre_tanh(model, Xs, A, tcfg):
    """각 창의 ScaledTanh 앞단 |α·x| > 2 비율 (모든 분기·채널·위치 평균)."""
    acts = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: acts.append(
        (mod.alpha * inp[0]).detach().abs().gt(2).float().flatten(1).mean(1)))
        for m in model.modules() if isinstance(m, ScaledTanh)]
    with torch.no_grad():
        xt = torch.tensor(Xs, dtype=torch.float32, device=DEVICE)
        model(patchify(xt, tcfg.patch_len, tcfg.stride), torch.tensor(A, device=DEVICE))
    for h in hooks:
        h.remove()
    # acts: 분기별 (B*P,) → 창 단위 평균
    B = len(Xs); P = tcfg.seq_len - tcfg.patch_len + 1
    a = torch.stack([x.view(B, P).mean(1) for x in acts]).mean(0)
    return a.cpu().numpy()


def predict(model, sc, X, A, tcfg):
    with torch.no_grad():
        xt = torch.tensor(sc.tx(X, A), dtype=torch.float32, device=DEVICE)
        p = model(patchify(xt, tcfg.patch_len, tcfg.stride), torch.tensor(A, device=DEVICE)).cpu().numpy()
    return sc.inv_y(p, A, X)


def run(fold_id):
    model, sc, fds, tcfg = train_one(fold_id)
    ic = [T.FEATURES.index(c) for c in ("ili", "ili_lag1", "ili_lag2", "ili_lag3", "delta_ili")]
    out = {}
    for split in ("train", "val", "test"):
        Xs, As, hi, beyond = [], [], [], []
        for ai, fd in fds:
            o, X, Y = fd.windows(split) if split != "test" else fd.windows("test")
            if len(o) == 0:
                continue
            q90 = fd.high_threshold; ymax = np.nanmax(fd.y_train)
            Xs.append(X); As.append(np.full(len(o), ai))
            hi.append(X[:, -1, T.FEATURES.index("ili")] >= q90)
            beyond.append(X[:, :, T.FEATURES.index("ili")].max(1) > ymax)
        X = np.concatenate(Xs); A = np.concatenate(As); hi = np.concatenate(hi); bd = np.concatenate(beyond)
        s = pre_tanh(model, sc.tx(X, A), A, tcfg)
        out[split] = dict(n=int(len(X)), sat_all=round(float(s.mean()), 3),
                          sat_high=round(float(s[hi].mean()), 3) if hi.any() else None,
                          sat_low=round(float(s[~hi].mean()), 3),
                          n_beyond_trainmax=int(bd.sum()),
                          sat_beyond=round(float(s[bd].mean()), 3) if bd.any() else None)
        if split == "val":
            # 진폭 응답: 입력 ILI 계열 s 배 → 예측 변화량이 s 배를 따라가는가 (고ILI 창)
            last = X[:, -1, T.FEATURES.index("ili")]
            base = predict(model, sc, X, A, tcfg) - last[:, None]
            resp = {}
            for k in (1.3, 1.6):
                Xk = X.copy(); Xk[..., ic] *= k
                dk = predict(model, sc, Xk, A, tcfg) - (last * k)[:, None]
                m = hi & (np.abs(base[:, 3]) > 1e-6)
                resp[str(k)] = dict(
                    mean_change_ratio_h4_highwin=round(float(np.median(dk[m, 3] / base[m, 3])), 3),
                    pred_level_ratio_h4_highwin=round(float(np.median(
                        (dk[m, 3] + last[m] * k) / (base[m, 3] + last[m]))), 3))
            out["amplitude_response_val"] = resp
    return out


if __name__ == "__main__":
    res = {f: run(f) for f in sys.argv[1].split(",")}
    (RES / "diag1010_saturation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
