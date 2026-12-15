"""Peak-Aware PatchTST 학습/평가 (rolling-origin, 사전학습, ablation)."""
import os, sys, json, time, copy, math, warnings
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from dataset import FoldData, FEATURES, AGE_GROUPS, MAX_H, load_panel
from splits import make_folds
from models import ModelConfig, PeakAwarePatchTST, patchify

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"; RES.mkdir(exist_ok=True)
CKPT = BASE / "checkpoints"; CKPT.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ILI_FEAT_IDX = [FEATURES.index(c) for c in ["ili", "ili_lag1", "ili_lag2", "ili_lag3"]]
DELTA_IDX = FEATURES.index("delta_ili")
PHASE_IDX = [FEATURES.index(c) for c in ["week_sin", "week_cos", "days_since_peak"]]
REVIN_TGT = FEATURES.index("ili")
ILI_IDX = FEATURES.index("ili")
ILI_ALL_IDX = [FEATURES.index(c) for c in ["ili", "ili_lag1", "ili_lag2", "ili_lag3"]]


# ============================================================ 학습 설정
class TrainConfig:
    def __init__(self, **kw):
        self.seq_len = 16
        self.patch_len = 4
        self.stride = 1
        self.pred_len = MAX_H
        self.epochs = 300
        self.batch_size = 64
        self.lr = 1e-3
        self.weight_decay = 1e-3
        self.patience = 30
        self.warmup = 15
        self.pooled = True              # 6개 연령군 통합 학습
        self.pretrain = True
        self.pretrain_epochs = 150
        self.pretrain_lr = 1e-3
        self.freeze_epochs = 20
        self.backbone_lr_mult = 0.1
        # --- peak-aware 손실 ---
        self.amp_weight = 0.0
        self.slope_weight = 0.10
        self.peak_area_weight = 0.10
        self.peak_area_threshold = 0.85
        self.overestimate_weight = 0.3
        self.delta_loss_weight = 0.0
        self.clip_mult = 2.0
        self.log_target = False
        self.anchor = False
        self.ratio_target = False
        self.ema_decay = 0.0   # >0이면 가중치 EMA 사용 (0.99 권장)
        self.alarm_weight = 0.0  # >0이면 보조 경보 분류 손실을 더한다 (D17 실험 3)
        self.peak_loss_baseline = False  # DL 베이스라인에 동일 peak 손실 적용
        # --- 손실 동물원 / 프로토콜 (리뷰 대응) ---
        self.loss_name = "proposed"     # losses.REGISTRY 키. 기존 동작과 동일한 기본값
        self.pinball_q = 0.9            # loss_name="pinball"일 때 분위수
        self.focal_gamma = 1.0          # loss_name="focal"일 때 감마
        self.protocol = "P0_hindcast"   # protocol.PROTOCOLS 키 (발표 지연 반영)
        self.nested_folds = False       # True면 보정 전용 시즌을 분리한 4분할 사용
        self.__dict__.update(kw)

    @property
    def lag_map(self):
        import protocol as _P
        return _P.lag_map_of(self.protocol)


# ============================================================ 손실
import losses as LOSSES


def compute_loss(pred, true, cfg, hi_mask, lo_mask):
    """cfg.loss_name 에 따라 목적함수를 선택 (기본 'proposed' = 기존 peak_aware_loss)."""
    return LOSSES.get(getattr(cfg, "loss_name", "proposed"))(pred, true, cfg, hi_mask, lo_mask)


def peak_aware_loss(pred, true, cfg, hi_mask, lo_mask):
    """hi_mask / lo_mask 는 원단위 ILI 수준 기준으로 사전 계산된 마스크.
    log/anchor 변환을 써도 'peak 영역'의 의미가 보존된다."""
    amp_w = 1.0 + cfg.amp_weight * true.abs()
    if true.shape[1] > 1 and cfg.slope_weight > 0:
        slope = torch.relu(true[:, 1:] - true[:, :-1])
        slope = torch.cat([slope[:, :1], slope], 1)
        w = amp_w * (1.0 + cfg.slope_weight * slope)
    else:
        w = amp_w
    loss = (w * (pred - true) ** 2).mean()

    if cfg.peak_area_weight > 0:
        hi, lo = hi_mask.float(), lo_mask.float()
        mid = (1.0 - hi) * (1.0 - lo)
        under = (pred < true).float() * hi
        hp = ((true - pred) ** 2 * under).sum() / (under.sum() + 1e-8)
        over = (pred > true).float() * lo
        lp = ((pred - true) ** 2 * over).sum() / (over.sum() + 1e-8)
        mp = ((pred - true) ** 2 * mid).sum() / (mid.sum() + 1e-8)
        loss = loss + cfg.peak_area_weight * (hp + cfg.overestimate_weight * lp + 0.5 * mp)

    if cfg.delta_loss_weight > 0 and true.shape[1] > 1:
        loss = loss + cfg.delta_loss_weight * (
            ((pred[:, 1:] - pred[:, :-1]) - (true[:, 1:] - true[:, :-1])) ** 2).mean()
    return loss


# ============================================================ 스케일링
class Scaler:
    """연령군별 정규화 + 선택적 log1p 변환 + 선택적 anchor(원점 대비 잔차 예측).

    - 연령군별 독립 정규화: 진폭이 5배 다른 연령군을 pooled 학습할 때 손실 지배 방지
    - log1p: ILI의 우편향/이분산 안정화 (역학 예측 관례)
    - anchor: y(t+h) - y(t) 를 예측 → persistence를 사전분포로 사용
    """
    def __init__(self, X, y, A, n_ages, log_target=False, anchor=False, feats=None):
        feats = feats or FEATURES
        fi = {c: j for j, c in enumerate(feats)}
        # ili가 피처에서 빠진 경우(보고 지연 실험) ili_lag1을 anchor 기준으로 사용
        self.ili_i = fi.get("ili", fi.get("ili_lag1", 0))
        self.delta_i = fi.get("delta_ili", None)
        self.lag1_i = fi.get("ili_lag1", None)
        self.ili_all = [fi[c] for c in ["ili", "ili_lag1", "ili_lag2", "ili_lag3"] if c in fi]
        self.n, self.log, self.anchor = n_ages, log_target, anchor
        Xl, yl = self._pre(X.copy(), y.copy())
        if anchor:
            yl = yl - Xl[:, -1, self.ili_i][:, None]
        self.y_mu = np.zeros(n_ages); self.y_sd = np.ones(n_ages)
        self.x_mu = np.zeros((n_ages, X.shape[-1])); self.x_sd = np.ones((n_ages, X.shape[-1]))
        for a in range(n_ages):
            m = A == a
            if m.sum() == 0: continue
            self.y_mu[a] = np.nanmean(yl[m]); self.y_sd[a] = np.nanstd(yl[m]) + 1e-8
            self.x_mu[a] = np.nanmean(Xl[m], (0, 1)); self.x_sd[a] = np.nanstd(Xl[m], (0, 1)) + 1e-8
            if not anchor:   # ILI 계열을 타깃과 동일 스케일로 → RevIN 역변환 정합
                for i in self.ili_all:
                    self.x_mu[a, i], self.x_sd[a, i] = self.y_mu[a], self.y_sd[a]
                if self.delta_i is not None:
                    self.x_mu[a, self.delta_i], self.x_sd[a, self.delta_i] = 0.0, self.y_sd[a]

    def _pre(self, X, y=None):
        if self.log:
            X[..., self.ili_all] = np.log1p(np.clip(X[..., self.ili_all], 0, None))
            if self.delta_i is not None and self.lag1_i is not None:
                X[..., self.delta_i] = X[..., self.ili_i] - X[..., self.lag1_i]
            if y is not None: y = np.log1p(np.clip(y, 0, None))
        return (X, y) if y is not None else X

    def tx(self, X, A):
        Xl = self._pre(X.copy())
        return (Xl - self.x_mu[A][:, None, :]) / self.x_sd[A][:, None, :]

    def ty(self, y, A, X=None):
        _, yl = self._pre(X.copy(), y.copy()) if X is not None else (None, np.log1p(np.clip(y, 0, None)) if self.log else y.copy())
        if self.anchor:
            Xl = self._pre(X.copy())
            yl = yl - Xl[:, -1, self.ili_i][:, None]
        return (yl - self.y_mu[A][:, None]) / self.y_sd[A][:, None]

    def inv_y(self, p, A, X=None):
        yl = p * self.y_sd[A][:, None] + self.y_mu[A][:, None]
        if self.anchor:
            Xl = self._pre(X.copy())
            yl = yl + Xl[:, -1, self.ili_i][:, None]
        return np.expm1(yl) if self.log else yl


# ============================================================ 데이터 조립
def collect(folds_data, split):
    Xs, Ys, As = [], [], []
    for ai, fd in folds_data:
        o, X, Y = fd.windows(split)
        if len(o) == 0: continue
        Xs.append(X); Ys.append(Y); As.append(np.full(len(o), ai))
    if not Xs: return None
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(As)


def to_loader(X, Y, A, sc, cfg, shuffle, hi_thr=None, lo_thr=None):
    """hi_thr/lo_thr: 연령군별 원단위 ILI 임계값 배열. peak 영역 마스크를 여기서 확정."""
    Xt = torch.tensor(sc.tx(X, A), dtype=torch.float32)
    Yt = torch.tensor(sc.ty(Y, A, X), dtype=torch.float32)
    At = torch.tensor(A, dtype=torch.long)
    if hi_thr is None:
        Hi = torch.zeros_like(Yt, dtype=torch.bool); Lo = torch.zeros_like(Yt, dtype=torch.bool)
    else:
        Hi = torch.tensor(Y >= hi_thr[A][:, None], dtype=torch.bool)
        Lo = torch.tensor(Y <  lo_thr[A][:, None], dtype=torch.bool)
    return DataLoader(TensorDataset(Xt, Yt, At, Hi, Lo), batch_size=cfg.batch_size,
                      shuffle=shuffle, drop_last=False)


# ============================================================ 사전학습 데이터
def pretrain_windows(name, cfg):
    d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{name}.csv", parse_dates=["date"])
    for c in FEATURES:
        if c not in d.columns: d[c] = np.nan
    X = d[FEATURES].to_numpy(float); y = d["ili"].to_numpy(float)
    valid = d["valid"].to_numpy(bool) if "valid" in d else np.isfinite(y)
    med = np.nanmedian(X[valid], 0); med = np.where(np.isfinite(med), med, 0.0)
    L, H = cfg.seq_len, cfg.pred_len
    o = [t for t in range(L - 1, len(y) - H)
         if valid[t - L + 1:t + 1].all() and valid[t + 1:t + 1 + H].all()]
    if not o: return None
    Xw = np.stack([X[t - L + 1:t + 1] for t in o])
    Xw = np.where(np.isfinite(Xw), Xw, med[None, None, :])
    Yw = np.stack([y[t + 1:t + 1 + H] for t in o])
    return Xw, Yw


def cutoff_pretrain(name, cfg, cutoff_date):
    """사전학습 데이터를 테스트 시작일 이전으로 절단 (설계서 §2.4)."""
    d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{name}.csv", parse_dates=["date"])
    d = d[d["date"] < cutoff_date]
    if len(d) < cfg.seq_len + cfg.pred_len + 20: return None
    tmp = BASE / "data" / "panel" / f"_tmp_{name}.csv"
    d.to_csv(tmp, index=False)
    try:
        return pretrain_windows(f"_tmp_{name}"[1:] if False else name, cfg) if False else _pw(d, cfg)
    finally:
        tmp.unlink(missing_ok=True)


def _rescale_to_fold(d: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
    """사전학습 코퍼스의 ILI 스케일을 **해당 폴드의 학습 구간** 분위수에 맞춘다.

    이전 구현은 한국 패널 '전체'(테스트 시즌 포함) 분위수를 썼다 → 누수.
    국가별로 자기 분위수를 계산해 폴드 학습 분위수로 사상하므로,
    테스트 구간 정보가 사전학습에 개입하지 않는다.
    """
    kq10, kq90 = np.nanquantile(y_train, 0.10), np.nanquantile(y_train, 0.90)
    if not np.isfinite(kq90 - kq10) or (kq90 - kq10) < 1e-6:
        return d
    d = d.copy()
    groups = d.groupby("country") if "country" in d.columns else [(None, d)]
    parts = []
    for _, g in (groups if not isinstance(groups, pd.DataFrame) else [(None, groups)]):
        g = g.copy()
        q10, q90 = np.nanquantile(g["ili"], 0.10), np.nanquantile(g["ili"], 0.90)
        if np.isfinite(q90 - q10) and (q90 - q10) > 1e-6:
            a = (kq90 - kq10) / (q90 - q10); b = kq10 - a * q10
            for c in ["ili", "ili_lag1", "ili_lag2", "ili_lag3"]:
                if c in g.columns:
                    g[c] = np.clip(a * g[c] + b, 0, None)
            g["ili"] = g["ili"].clip(upper=1.2 * np.nanmax(y_train))
            if "delta_ili" in g.columns:
                g["delta_ili"] = g["ili"].diff()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _pw(d, cfg, feats=None):
    """사전학습 윈도우 생성. country 컬럼이 있으면 국가 경계를 넘지 않도록 분리."""
    feats = feats or FEATURES
    d = d.copy()
    for c in feats:
        if c not in d.columns: d[c] = np.nan
    groups = [g for _, g in d.groupby("country")] if "country" in d.columns else [d]
    Xs, Ys = [], []
    L, H = cfg.seq_len, cfg.pred_len
    # 발표 지연 시프트 — 미세조정(FoldData)과 **같은 규칙**을 사전학습에도 적용한다.
    # 적용하지 않으면 P1에서 "지연 없는 입력으로 사전학습 → 지연된 입력으로 미세조정"이 되어
    # 사전학습 표현이 미세조정 입력과 어긋난다 (누수는 아니지만 제안 모델에만 불리한 불일치).
    lag_map = {c: k for c, k in (getattr(cfg, "lag_map", None) or {}).items() if c in feats}
    max_lag = max(lag_map.values(), default=0)
    for g in groups:
        g = g.sort_values("date").reset_index(drop=True)
        X = g[feats].to_numpy(float); y = g["ili"].to_numpy(float)
        for c, k in lag_map.items():
            j = feats.index(c); col = X[:, j].copy()
            X[k:, j] = col[:-k]; X[:k, j] = np.nan
        valid = g["valid"].to_numpy(bool) if "valid" in g else np.isfinite(y)
        if valid.sum() < L + H + 5: continue
        med = np.nanmedian(X[valid], 0); med = np.where(np.isfinite(med), med, 0.0)
        o = [t for t in range(L - 1 + max_lag, len(y) - H)
             if valid[t - L + 1 - max_lag:t + 1].all() and valid[t + 1:t + 1 + H].all()]
        if not o: continue
        Xw = np.stack([X[t - L + 1:t + 1] for t in o])
        Xw = np.where(np.isfinite(Xw), Xw, med[None, None, :])
        Xs.append(Xw); Ys.append(np.stack([y[t + 1:t + 1 + H] for t in o]))
    if not Xs: return None
    return np.concatenate(Xs), np.concatenate(Ys)


# ============================================================ 학습 루프
def run_epochs(model, dl_tr, dl_va, cfg, tcfg, epochs, lr, patience,
               param_groups=None, verbose=False):
    opt = torch.optim.AdamW(param_groups or model.parameters(), lr=lr,
                            weight_decay=tcfg.weight_decay)
    best, best_state, bad = np.inf, None, 0
    # --- 가중치 EMA ---
    # GPU 커널 비결정성이 조기종료 시점 차이로 증폭되어 실행 간 분산이 커지는 문제를 완화한다.
    # 중복 대조군(A0_dup) Δ로 노이즈 바닥을 측정한 결과 2시드 0.36 / 5시드 0.11 이었다.
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()} \
        if getattr(tcfg, "ema_decay", 0) > 0 else None
    for ep in range(epochs):
        f = min(1.0, (ep + 1) / max(1, tcfg.warmup))
        cur = lr * f * (0.5 * (1 + math.cos(math.pi * min(1.0, ep / epochs))) if ep >= tcfg.warmup else 1.0)
        for g in opt.param_groups:
            g["lr"] = cur * g.get("lr_mult", 1.0)
        model.train()
        for Xb, Yb, Ab, Hb, Lb in dl_tr:
            Xb, Yb, Ab = Xb.to(DEVICE), Yb.to(DEVICE), Ab.to(DEVICE)
            Hb, Lb = Hb.to(DEVICE), Lb.to(DEVICE)
            opt.zero_grad()
            p = model(patchify(Xb, cfg.patch_len, cfg.stride),
                      Ab if getattr(model, "age_emb", None) is not None else None)
            loss = compute_loss(p, Yb, tcfg, Hb, Lb)
            # 보조 경보 손실: 고ILI 초과 여부를 직접 맞히게 한다 (D17 실험 3).
            # 회귀만으로는 임계 근처의 순위가 최적화되지 않으므로 분류 목표를 병행한다.
            lg = getattr(model, "_alarm_logits", None)
            if lg is not None and getattr(tcfg, "alarm_weight", 0) > 0:
                loss = loss + tcfg.alarm_weight * nn.functional.binary_cross_entropy_with_logits(
                    lg, Hb.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ema is not None:
            d = tcfg.ema_decay
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
                    else:
                        ema[k] = v.detach().clone().float()
        # validation
        model.eval(); vs, vn = 0.0, 0
        with torch.no_grad():
            for Xb, Yb, Ab, _, _ in dl_va:
                Xb, Yb, Ab = Xb.to(DEVICE), Yb.to(DEVICE), Ab.to(DEVICE)
                p = model(patchify(Xb, cfg.patch_len, cfg.stride),
                          Ab if getattr(model, "age_emb", None) is not None else None)
                vs += float(torch.abs(p - Yb).mean()) * len(Xb); vn += len(Xb)
        v = vs / max(vn, 1)
        if v < best - 1e-5:
            src_sd = ema if ema is not None else model.state_dict()
            best, best_state, bad = v, {k: t.detach().clone() for k, t in src_sd.items()}, 0
        else:
            bad += 1
            if bad >= patience: break
        if verbose and ep % 25 == 0:
            print(f"      ep{ep:3d} val_mae(z)={v:.4f} best={best:.4f}")
    if best_state is not None:
        tgt = model.state_dict()
        model.load_state_dict({k: v.to(tgt[k].dtype) for k, v in best_state.items()})
    return best


def build_model(tcfg, ablation, n_ages, feats=None):
    feats = feats or FEATURES
    fi = {c: j for j, c in enumerate(feats)}
    mc = ModelConfig(
        in_features=len(feats), seq_len=tcfg.seq_len, patch_len=tcfg.patch_len,
        stride=tcfg.stride, pred_len=tcfg.pred_len,
        delta_ili_idx=fi.get("delta_ili", fi.get("ili_lag1", 0)),
        ili_idx=fi.get("ili", fi.get("ili_lag1", 0)),
        revin_target_idx=fi.get("ili", fi.get("ili_lag1", 0)),
        phase_feat_indices=[fi[c] for c in ["week_sin", "week_cos", "days_since_peak"] if c in fi],
        n_age_groups=n_ages,
    )
    if getattr(tcfg, 'anchor', False) and not ablation.get('force_revin', False):
        mc.use_revin = False
    for k, v in ablation.items():
        if k == 'force_revin': continue
        if hasattr(mc, k): setattr(mc, k, v)
    return PeakAwarePatchTST(mc).to(DEVICE), mc


# ============================================================ 폴드 실행
def run_fold(fold, tcfg, ablation, seed, verbose=False, splits=("test",)):
    """연령 처리 모드(`_age_mode`) 지원:
       pooled  — 6개 연령군을 한 모델로 학습 + 연령 임베딩 (기본)
       no_emb  — 6개 연령군 통합 학습이나 연령 임베딩 없음
       per_age — 연령군마다 독립 모델을 학습
    """
    mode = ablation.get("_age_mode", "pooled")
    if mode == "per_age":
        rows = []
        for ai, age in enumerate(AGE_GROUPS):
            sub = dict(ablation); sub["_age_mode"] = "no_emb"; sub["_only_ages"] = [ai]
            rows += _run_fold_impl(fold, tcfg, sub, seed, verbose, splits)
        return rows
    return _run_fold_impl(fold, tcfg, ablation, seed, verbose, splits)


def _run_fold_impl(fold, tcfg, ablation, seed, verbose=False, splits=("test",)):
    torch.manual_seed(seed); np.random.seed(seed)
    ages = AGE_GROUPS if tcfg.pooled else [ablation.get("_age")]
    feats = ablation.get("_features") or FEATURES
    only = ablation.get("_only_ages")
    n_emb = 0 if ablation.get("_age_mode", "pooled") in ("no_emb",) else len(AGE_GROUPS)
    lm = tcfg.lag_map
    fds = [(i, FoldData(fold, a, seq_len=tcfg.seq_len, max_h=tcfg.pred_len, features=feats,
                        lag_map=lm))
           for i, a in enumerate(AGE_GROUPS) if only is None or i in only]
    fidx = {c: j for j, c in enumerate(feats)}

    tr = collect(fds, "train"); va = collect(fds, "val")
    if tr is None or va is None: return []
    Xtr, Ytr, Atr = tr; Xva, Yva, Ava = va

    # --- 진폭 증강 (D14): 학습 구간만 s배로 복제해 '본 적 없는 규모'를 미리 학습시킨다.
    # 기록적 피크(학습 최대의 1.55배) 시즌에서 과소 외삽하는 문제를 겨냥한다.
    # 검증·보정·테스트는 건드리지 않는다.
    if ablation.get("_amp_aug"):
        ic = [fidx[c] for c in ("ili", "ili_lag1", "ili_lag2", "ili_lag3", "delta_ili") if c in fidx]
        Xs, Ys, As = [Xtr], [Ytr], [Atr]
        for sc_ in ablation["_amp_aug"]:
            Xa = Xtr.copy(); Xa[..., ic] *= sc_
            Xs.append(Xa); Ys.append(Ytr * sc_); As.append(Atr)
        Xtr = np.concatenate(Xs); Ytr = np.concatenate(Ys); Atr = np.concatenate(As)

    # ---------- 1012-개선: 한국+외부 공동 학습 (docs/protocol_1012_corpus_joint.md) ----------
    # 외부 코퍼스 창(테스트 시작 전 절단·폴드 분위수 정규화·같은 지연 규칙)을 한국 학습 창의 r배만큼 섞는다.
    # 외부 창은 연령 인덱스 len(AGE_GROUPS)(=외부)로 표시하고, 검증·보정·테스트는 한국만 쓴다.
    n_grp = len(AGE_GROUPS)
    if ablation.get("_joint_src"):
        te_start_j = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
        dj = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{ablation['_joint_src']}.csv", parse_dates=["date"])
        dj = _rescale_to_fold(dj[dj["date"] < te_start_j], Ytr)
        pwj = _pw(dj, tcfg, feats)
        if pwj is not None:
            Xj, Yj = pwj
            k = min(len(Xj), int(ablation.get("_joint_ratio", 1.0) * len(Xtr)))
            sel = np.random.default_rng(seed + 991).choice(len(Xj), size=k, replace=False)
            Xtr = np.concatenate([Xtr, Xj[sel]]); Ytr = np.concatenate([Ytr, Yj[sel]])
            Atr = np.concatenate([Atr, np.full(k, n_grp, dtype=Atr.dtype)])
            n_grp += 1
            if n_emb: n_emb = n_grp

    sc = Scaler(Xtr, Ytr, Atr, n_grp, tcfg.log_target, tcfg.anchor, feats)
    # peak 영역 임계값: 연령군별 원단위 ILI 기준 (학습 구간에서만 산출)
    hi_thr = np.zeros(n_grp); lo_thr = np.zeros(n_grp)
    for a in range(n_grp):
        m = Atr == a
        if m.sum() == 0: continue
        hi_thr[a] = np.quantile(Ytr[m], tcfg.peak_area_threshold)
        lo_thr[a] = np.quantile(Ytr[m], 0.5)
    dl_tr = to_loader(Xtr, Ytr, Atr, sc, tcfg, True, hi_thr, lo_thr)
    dl_va = to_loader(Xva, Yva, Ava, sc, tcfg, False, hi_thr, lo_thr)

    model, mc = build_model(tcfg, ablation, n_emb, feats)

    # ---------- 사전학습 (HK → US), 테스트 시작일 이전으로 절단 ----------
    if tcfg.pretrain and ablation.get("pretrain", True):
        te_start = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
        for src in ablation.get("pretrain_sources", ["hk", "us"]):
            d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{src}.csv", parse_dates=["date"])
            d = d[d["date"] < te_start]
            d = _rescale_to_fold(d, Ytr)   # 폴드 학습 구간 분위수로 정규화 (누수 차단)
            pw = _pw(d, tcfg, feats)
            if pw is None: continue
            Xp, Yp = pw
            scp = Scaler(Xp, Yp, np.zeros(len(Xp), dtype=int), 1, tcfg.log_target, tcfg.anchor, feats)
            n = len(Xp); cut = int(n * 0.85)
            rng = np.random.default_rng(seed); perm = rng.permutation(n)
            Xp, Yp = Xp[perm], Yp[perm]
            Ap = np.zeros(n, dtype=int)
            phi = np.array([np.quantile(Yp[:cut], tcfg.peak_area_threshold)])
            plo = np.array([np.quantile(Yp[:cut], 0.5)])
            dlp_tr = to_loader(Xp[:cut], Yp[:cut], Ap[:cut], scp, tcfg, True, phi, plo)
            dlp_va = to_loader(Xp[cut:], Yp[cut:], Ap[cut:], scp, tcfg, False, phi, plo)
            run_epochs(model, dlp_tr, dlp_va, mc, tcfg,
                       tcfg.pretrain_epochs, tcfg.pretrain_lr, 25, verbose=False)
            if verbose: print(f"    [pretrain {src.upper()}] n={n} (<{te_start.date()})")

        # Stage 1: backbone freeze
        bb = [model.cross_var, model.embed, model.mixer, model.encoder]
        for m in bb:
            if m is not None:
                for p in m.parameters(): p.requires_grad = False
        run_epochs(model, dl_tr, dl_va, mc, tcfg,
                   tcfg.freeze_epochs, tcfg.lr, tcfg.freeze_epochs)
        for m in bb:
            if m is not None:
                for p in m.parameters(): p.requires_grad = True
        groups = [
            {"params": [p for m in bb if m is not None for p in m.parameters()],
             "lr_mult": tcfg.backbone_lr_mult},
            {"params": [p for n_, p in model.named_parameters()
                        if not any(n_.startswith(k) for k in
                                   ["cross_var", "embed", "mixer", "encoder"])], "lr_mult": 1.0},
        ]
    else:
        groups = None

    run_epochs(model, dl_tr, dl_va, mc, tcfg,
               tcfg.epochs, tcfg.lr, tcfg.patience, groups, verbose)

    # ---------- F5 동결용 저장 (1012 재실행, docs/protocol_1011_prospective_freeze.md §4) ----------
    # 회고 평가에 쓰인 바로 그 가중치를 전향 평가에 쓰기 위해 F5 학습 직후 저장한다.
    if fold.fold_id == "F5" and os.environ.get("INFLU_SAVE_F5"):
        import hashlib
        meta = dict(tcfg=dict(vars(tcfg)), ablation={k: v for k, v in ablation.items()
                                                             if isinstance(v, (str, int, float, bool, list, tuple, type(None)))})
        key = hashlib.md5(json.dumps(meta, sort_keys=True, default=str).encode()).hexdigest()[:10]
        out = CKPT / "F5"; out.mkdir(parents=True, exist_ok=True)
        stem = f"{ablation.get('_name', 'peakaware')}__{key}__s{seed}"
        torch.save(dict(state=model.state_dict(), mc=mc, scaler=sc, n_emb=n_emb, feats=list(feats),
                        ymax={fd.age: float(np.nanmax(fd.y_train)) for _, fd in fds}, meta=meta),
                   out / f"{stem}.pt")
        (out / f"{stem}.json").write_text(json.dumps(meta, sort_keys=True, default=str, ensure_ascii=False, indent=1))

    # ---------- 진폭 스트레스 검증 (D14) ----------
    # 검증 시즌의 ILI 계열 입력과 타깃을 함께 s배 한다 = "같은 유행 모양, 더 큰 규모".
    # 여기서 덜 무너지는 설정이 기록적 피크에 강한 설정이다. 테스트는 쓰지 않는다.
    model.eval(); rows = []
    for s_ in (ablation.get("_stress_scales") or ()):
        ic = [fidx[c] for c in ("ili", "ili_lag1", "ili_lag2", "ili_lag3", "delta_ili") if c in fidx]
        for ai, fd in fds:
            for h in range(1, tcfg.pred_len + 1):
                t_list, tau_list = fd.test_targets(h, "val")
                if len(t_list) == 0: continue
                Xte = fd.window_at(t_list).copy()
                Xte[..., ic] *= s_
                Aidx = np.full(len(Xte), ai, dtype=int)
                Xt = torch.tensor(sc.tx(Xte, Aidx), dtype=torch.float32).to(DEVICE)
                At = torch.tensor(Aidx, dtype=torch.long, device=DEVICE) if n_emb else None
                with torch.no_grad():
                    p = model(patchify(Xt, tcfg.patch_len, tcfg.stride), At).cpu().numpy()
                yp = sc.inv_y(p, Aidx, Xte)[:, h - 1]
                yp = np.clip(yp, 0, tcfg.clip_mult * np.nanmax(fd.y_train) * s_)
                rows += [dict(model=ablation.get("_name", "peakaware"), fold=fold.fold_id,
                              age_group=fd.age, horizon=h, target_idx=int(a),
                              split=f"valx{s_:g}", date=pd.Timestamp(d), y_true=float(b) * s_,
                              y_pred=float(c), seed=seed)
                         for a, d, b, c in zip(tau_list, fd.dates[tau_list], fd.y[tau_list], yp)]

    for split in splits:
     for ai, fd in fds:
        for h in range(1, tcfg.pred_len + 1):
            t_list, tau_list = fd.test_targets(h, split)
            if len(t_list) == 0: continue
            Xte = fd.window_at(t_list)
            Aidx = np.full(len(Xte), ai, dtype=int)
            Xt = torch.tensor(sc.tx(Xte, Aidx), dtype=torch.float32).to(DEVICE)
            At = torch.tensor(Aidx, dtype=torch.long, device=DEVICE) if n_emb else None
            with torch.no_grad():
                p = model(patchify(Xt, tcfg.patch_len, tcfg.stride), At).cpu().numpy()
            yp = sc.inv_y(p, Aidx, Xte)[:, h - 1]
            # 도메인 제약: 음수 불가 + 학습셋 최대치의 tcfg.clip_mult 배 상한
            yp = np.clip(yp, 0, tcfg.clip_mult * np.nanmax(fd.y_train))
            rows += [dict(model=ablation.get("_name", "peakaware"), fold=fold.fold_id,
                          age_group=fd.age, horizon=h, target_idx=int(a), split=split,
                          date=pd.Timestamp(d), y_true=float(b), y_pred=float(c), seed=seed)
                     for a, d, b, c in zip(tau_list, fd.dates[tau_list], fd.y[tau_list], yp)]
    return rows


def run_config(name, ablation, tcfg=None, seeds=(0, 1, 2), verbose=False, splits=("test",)):
    tcfg = tcfg or TrainConfig()
    ablation = dict(ablation); ablation["_name"] = name
    rows = []
    t0 = time.time()
    for seed in seeds:
        for fold in make_folds(nested=getattr(tcfg, 'nested_folds', False)):
            r = run_fold(fold, tcfg, ablation, seed, verbose, splits)
            rows += r
        print(f"  [{name}] seed={seed} 완료 ({time.time()-t0:.0f}s, 누적 {len(rows)})")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "peakaware"
    seeds = tuple(int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0"]))
    df = run_config(name, {}, seeds=seeds, verbose=True)
    out = RES / f"preds_{name}.csv"
    df.to_csv(out, index=False)
    print(f"저장 → {out} ({len(df)} rows)")
