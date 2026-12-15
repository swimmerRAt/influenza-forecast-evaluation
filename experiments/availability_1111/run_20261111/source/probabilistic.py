"""확률예측 평가 — MC Dropout + WIS + PIC (Yoon et al. 2026 관례에 맞춤).

핵심 질문:
  비대칭 peak 가중 손실이 **피크 구간의 예측구간 커버리지**를 개선하는가?

리뷰 §4 대응 — 검증셋 이중 사용 제거:
  기존 구현은 같은 검증 시즌을 (a) 조기종료·모델선택 (b) conformal 보정에 모두 썼다.
  CQR의 유한표본 보장은 보정셋이 모델 적합과 독립일 것을 전제하므로 그 보장이 무효였다.
  이제 nested 4분할(train/tune/cal/test)에서 **보정 전용 시즌(cal)** 으로 보정하고,
  기존 방식(val 보정)도 함께 산출해 두 결과를 나란히 보고한다.
    c*  열 : cal 시즌 보정 (분리됨 — 주 결과)
    v*  열 : val 시즌 보정 (기존 방식 — 이중 사용, 비교용)
    q*  열 : 보정 없음 (순수 MC Dropout)
  그래도 시계열의 교환가능성 위반은 남으므로 "경험적 커버리지"로만 기술한다.

Yoon et al.(Epidemics 2026)은 자신들의 95% 구간이 "체계적으로 과소 커버"한다고 보고했다
(intervals are on average too narrow). 우리 손실이 이 실패를 완화한다면,
점예측 편향 감소와 달리 **설계상 자명하지 않은 독립적 기여**가 된다.

MC Dropout 구현 주의:
  `model.train()`은 BatchNorm까지 학습 모드로 바꾸므로 쓰면 안 된다.
  **Dropout 모듈만** 학습 모드로 켜고 나머지는 eval을 유지한다.
"""
import sys, time, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from dataset import FoldData, FEATURES, AGE_GROUPS, MAX_H
from splits import make_folds
from models import patchify
import metrics as M
from train import (TrainConfig, Scaler, collect, to_loader, DEVICE, RES,
                   build_model, run_epochs, _pw, _rescale_to_fold, BASE)

N_PASSES = 200          # Yoon et al.은 300; 계산 예산상 200 (수렴 충분)
Q = M.FLUSIGHT_Q


def cqr_calibrate(q_val, y_val, q_test, q_levels=Q):
    """Conformalized Quantile Regression (Romano et al. 2019).

    MC Dropout은 인식적(epistemic) 불확실성만 포착해 구간이 체계적으로 좁다
    — Yoon et al.(2026)도 같은 과소 커버를 보고했다.
    검증셋을 보정셋으로 삼아 각 대칭 구간을 유한표본 커버리지가 보장되도록 넓힌다.

    q_val:(Nv,Q) 검증 분위수, y_val:(Nv,) 검증 관측, q_test:(Nt,Q) 테스트 분위수
    """
    ql = np.asarray(q_levels, float)
    out = q_test.copy()
    n = len(y_val)
    if n < 10:
        return out
    for i, lv in enumerate(ql):
        if lv >= 0.5:
            continue
        j = int(np.argmin(np.abs(ql - (1.0 - lv))))
        alpha = 2.0 * lv                                   # 명목 커버리지 1-alpha
        # 적합도 점수: 구간 밖으로 벗어난 정도
        E = np.maximum(q_val[:, i] - y_val, y_val - q_val[:, j])
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        if k < 1 or k > n:
            continue
        Qhat = np.sort(E)[k - 1]
        out[:, i] = q_test[:, i] - Qhat
        out[:, j] = q_test[:, j] + Qhat
    # 분위수 단조성 회복
    return np.sort(out, axis=1)


def enable_mc_dropout(model):
    """Dropout 모듈만 학습 모드로 — BatchNorm은 eval 유지 (중요)."""
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(); n += 1
        elif isinstance(m, (nn.LSTM, nn.GRU)) and getattr(m, "dropout", 0) > 0:
            m.train(); n += 1
    return n


def mc_predict(model, X, age_idx, tcfg, n_passes=N_PASSES):
    """(n_passes, N, H) 표본을 뽑아 반환."""
    enable_mc_dropout(model)
    Xt = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    At = torch.tensor(age_idx, dtype=torch.long, device=DEVICE) \
        if getattr(model, "age_emb", None) is not None else None
    out = []
    with torch.no_grad():
        for _ in range(n_passes):
            p = model(patchify(Xt, tcfg.patch_len, tcfg.stride), At)
            out.append(p.cpu().numpy())
    return np.stack(out)


def run_fold_prob(fold, tcfg, ablation, seed):
    """한 폴드 학습 후 MC Dropout으로 분위수 예측을 산출."""
    torch.manual_seed(seed); np.random.seed(seed)
    feats = FEATURES
    fds = [(i, FoldData(fold, a, seq_len=tcfg.seq_len, max_h=tcfg.pred_len, features=feats,
                        lag_map=tcfg.lag_map))
           for i, a in enumerate(AGE_GROUPS)]
    tr, va = collect(fds, "train"), collect(fds, "val")
    if tr is None or va is None: return []
    Xtr, Ytr, Atr = tr; Xva, Yva, Ava = va

    sc = Scaler(Xtr, Ytr, Atr, len(AGE_GROUPS), tcfg.log_target, tcfg.anchor, feats)
    hi_thr = np.zeros(len(AGE_GROUPS)); lo_thr = np.zeros(len(AGE_GROUPS))
    for a in range(len(AGE_GROUPS)):
        m = Atr == a
        if m.sum() == 0: continue
        hi_thr[a] = np.quantile(Ytr[m], tcfg.peak_area_threshold)
        lo_thr[a] = np.quantile(Ytr[m], 0.5)
    dl_tr = to_loader(Xtr, Ytr, Atr, sc, tcfg, True, hi_thr, lo_thr)
    dl_va = to_loader(Xva, Yva, Ava, sc, tcfg, False, hi_thr, lo_thr)

    model, mc = build_model(tcfg, ablation, len(AGE_GROUPS), feats)

    # 사전학습 (누수 차단된 폴드별 재정규화 적용)
    if tcfg.pretrain and ablation.get("pretrain", True):
        te_start = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
        for src in ablation.get("pretrain_sources", ["multi"]):
            d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{src}.csv", parse_dates=["date"])
            d = d[d["date"] < te_start]
            d = _rescale_to_fold(d, Ytr)
            pw = _pw(d, tcfg, feats)
            if pw is None: continue
            Xp, Yp = pw
            scp = Scaler(Xp, Yp, np.zeros(len(Xp), int), 1, tcfg.log_target, tcfg.anchor, feats)
            n = len(Xp); cut = int(n * 0.85)
            rng = np.random.default_rng(seed); perm = rng.permutation(n)
            Xp, Yp = Xp[perm], Yp[perm]
            Ap = np.zeros(n, dtype=int)
            phi = np.array([np.quantile(Yp[:cut], tcfg.peak_area_threshold)])
            plo = np.array([np.quantile(Yp[:cut], 0.5)])
            run_epochs(model, to_loader(Xp[:cut], Yp[:cut], Ap[:cut], scp, tcfg, True, phi, plo),
                       to_loader(Xp[cut:], Yp[cut:], Ap[cut:], scp, tcfg, False, phi, plo),
                       mc, tcfg, tcfg.pretrain_epochs, tcfg.pretrain_lr, 25)
        bb = [model.cross_var, model.embed, model.mixer, model.encoder]
        for m_ in bb:
            if m_ is not None:
                for p_ in m_.parameters(): p_.requires_grad = False
        run_epochs(model, dl_tr, dl_va, mc, tcfg, tcfg.freeze_epochs, tcfg.lr, tcfg.freeze_epochs)
        for m_ in bb:
            if m_ is not None:
                for p_ in m_.parameters(): p_.requires_grad = True
        groups = [
            {"params": [p_ for m_ in bb if m_ is not None for p_ in m_.parameters()],
             "lr_mult": tcfg.backbone_lr_mult},
            {"params": [p_ for n_, p_ in model.named_parameters()
                        if not any(n_.startswith(k) for k in
                                   ["cross_var", "embed", "mixer", "encoder"])], "lr_mult": 1.0},
        ]
    else:
        groups = None
    run_epochs(model, dl_tr, dl_va, mc, tcfg, tcfg.epochs, tcfg.lr, tcfg.patience, groups)

    # ---------- MC Dropout 분위수 예측 ----------
    def quantiles_for(fd, ai, h, split):
        t_list, tau_list = fd.test_targets(h, split)
        if len(t_list) == 0:
            return None
        Xw = fd.window_at(t_list)
        Aidx = np.full(len(Xw), ai, dtype=int)
        samp = mc_predict(model, sc.tx(Xw, Aidx), Aidx, tcfg)[:, :, h - 1]   # (P,N)
        inv = np.stack([sc.inv_y(np.repeat(s[:, None], tcfg.pred_len, 1), Aidx, Xw)[:, h - 1]
                        for s in samp])
        inv = np.clip(inv, 0, tcfg.clip_mult * np.nanmax(fd.y_train))
        return np.quantile(inv, Q, axis=0).T, tau_list, fd.y[tau_list], fd.dates[tau_list]

    rows = []
    for ai, fd in fds:
        for h in range(1, tcfg.pred_len + 1):
            te = quantiles_for(fd, ai, h, "test")
            if te is None: continue
            q_te, tau_list, y_te, dates = te
            va = quantiles_for(fd, ai, h, "val")
            ca = quantiles_for(fd, ai, h, "cal")
            q_val = cqr_calibrate(va[0], va[2], q_te) if va is not None else q_te   # 기존(이중 사용)
            q_cal = cqr_calibrate(ca[0], ca[2], q_te) if ca is not None else q_val  # 분리 보정
            for k, (a_, d_, yt_) in enumerate(zip(tau_list, dates, y_te)):
                r = dict(model=ablation.get("_name", "prob"), fold=fold.fold_id,
                         age_group=fd.age, horizon=h, target_idx=int(a_),
                         date=pd.Timestamp(d_), y_true=float(yt_), seed=seed,
                         cal_source=("cal" if ca is not None else "val"),
                         y_pred=float(q_te[k, len(Q) // 2]))
                for qi, qv in enumerate(Q):
                    r[f"q{qv:.3f}"] = float(q_te[k, qi])        # 순수 MC Dropout
                    r[f"c{qv:.3f}"] = float(q_cal[k, qi])       # 보정 전용 시즌 (주 결과)
                    r[f"v{qv:.3f}"] = float(q_val[k, qi])       # 검증셋 재사용 (기존 방식)
                rows.append(r)
    return rows


def main(lams=(0.0, 0.4, 2.0), seeds=(0, 1, 2), proto="P1_realtime", nested=True):
    out, t0 = [], time.time()
    for lam in lams:
        tcfg = TrainConfig(anchor=True, peak_area_weight=lam,
                           protocol=proto, nested_folds=nested)
        for seed in seeds:
            for fold in make_folds(nested=nested):
                out += run_fold_prob(fold, tcfg,
                                     {"_name": f"prob_L{lam}", "pretrain_sources": ["multi"]},
                                     seed)
        d = pd.DataFrame(out)
        print(f"  >> prob_L{lam}  누적 {len(d)}행  ({time.time()-t0:.0f}s)", flush=True)
    d = pd.DataFrame(out)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    sfx = f"_L{'-'.join(f'{x:g}' for x in lams)}_s{min(seeds)}-{max(seeds)}"
    out_p = RES / f"preds_prob_{tag}{sfx}.csv"
    d.to_csv(out_p, index=False)
    print(f"저장 → {out_p.name} ({len(d)} rows)")
    return d


if __name__ == "__main__":
    ls = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.0, 0.4, 2.0]
    sd = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2)
    pr = sys.argv[3] if len(sys.argv) > 3 else "P1_realtime"
    main(ls, sd, pr)
