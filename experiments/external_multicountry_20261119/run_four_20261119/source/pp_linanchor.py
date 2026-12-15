"""PP-Former + 선형 앵커 (2026-10-10, 교수님 2차 피드백 1–3 대응).

anchored decoding 의 기준점을 '마지막 발표값 y(t-1)'에서 '튜닝된 Ridge-AT 예측'으로 바꾼다.
네트워크는 y(t+h) − ridge_h(x_t) 를 예측한다 — 선형 예측이 놓친 부분만 학습한다.

Ridge 기준점 (폴드·연령군·호라이즌별, alpha = strict_baseline_params.json 의 폴드별 값,
             적합 방식은 baselines_rt.regress 와 같다: 16주 창 펼침 → StandardScaler → Ridge,
             목표 = y(t+h) − 마지막 발표값)
  학습 창    : 학습 시즌 창을 시간순 K=5 연속 블록으로 나눈 교차적합 (자기 표본 예측 금지)
  검증 창    : 학습 시즌만으로 적합 (검증 시즌은 보지 않는다)
  보정·테스트: 학습+검증으로 적합 = Ridge-AT@strict 와 같은 예측 (check_ridge 로 확인)

사전학습은 기존과 같다(마지막 발표값 앵커). 미세조정부터 잔차 목표를 쓴다.
구조 변형·손실 후보·시드·조기종료·클리핑은 improve_stage2 와 같다.

출력: results/preds_linanchor_{proto}_{variant}{tag}.csv, family = "pplin_{variant}"
      (preds_losszoo_* 와 이름을 달리해 기존 집계 스크립트가 읽지 않게 한다)
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train as T
from train import TrainConfig, RES, BASE, DEVICE, collect, run_epochs, build_model, _pw, _rescale_to_fold
from dataset import FoldData, AGE_GROUPS
from splits import make_folds
from models import patchify
from loss_zoo import conditions
from improve_stage2 import VARIANTS

N_BLOCKS = 5
ALPHA = {f: v["params"]["alpha"] for f, v in
         json.loads((RES / "strict_baseline_params.json").read_text())["ridge_anchor_tuned"].items()}


# ============================================================ Ridge 기준점
class RidgeBase:
    """한 (폴드, 연령군)의 Ridge-AT 기준점. 창 X(N,L,F) → (N,H) 예측."""

    def __init__(self, fd, alpha, n_blocks=N_BLOCKS):
        self.fd, self.alpha, self.H = fd, alpha, fd.H
        self.ili_i = fd.features.index("ili")
        tr_o, tr_X, tr_Y = fd.windows("train")
        va_o, va_X, va_Y = fd.windows("val")
        self.tr = (tr_o, tr_X, tr_Y)
        self.va = (va_o, va_X, va_Y)
        self.m_tr = self._fit(tr_X, tr_Y)
        self.m_tv = (self._fit(np.concatenate([tr_X, va_X]), np.concatenate([tr_Y, va_Y]))
                     if len(va_o) else self.m_tr)
        # 학습 창 교차적합: 시간순 연속 블록
        oos = np.full_like(tr_Y, np.nan, dtype=float)
        blocks = np.array_split(np.arange(len(tr_o)), min(n_blocks, len(tr_o)))
        for b in blocks:
            keep = np.setdiff1d(np.arange(len(tr_o)), b)
            m = self._fit(tr_X[keep], tr_Y[keep])
            oos[b] = self._pred(m, tr_X[b])
        self.train_oos = oos

    def _fit(self, X, Y):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        F = X.reshape(len(X), -1)
        sc = StandardScaler().fit(F)
        Fs = sc.transform(F)
        a = X[:, -1, self.ili_i]
        return sc, [Ridge(alpha=self.alpha).fit(Fs, Y[:, h] - a) for h in range(self.H)]

    def _pred(self, m, X):
        sc, ms = m
        Fs = sc.transform(X.reshape(len(X), -1))
        a = X[:, -1, self.ili_i]
        return np.stack([r.predict(Fs) + a for r in ms], 1)

    def at(self, X, split):
        """예측 시점 기준점. val 은 학습 적합, cal·test 는 학습+검증 적합."""
        return self._pred(self.m_tr if split in ("train", "val") else self.m_tv, X)


# ============================================================ 잔차 스케일러
class LinScaler(T.Scaler):
    """입력 정규화는 기존 anchored PP-Former 와 같고, 타깃만 y − 기준점 으로 바꾼다."""

    def __init__(self, X, y, A, n_ages, B, feats):
        super().__init__(X, y, A, n_ages, False, True, feats)
        r = y - B
        for a in range(n_ages):
            m = A == a
            if m.sum() == 0:
                continue
            self.y_mu[a] = np.nanmean(r[m]); self.y_sd[a] = np.nanstd(r[m]) + 1e-8

    def ty_b(self, y, A, B):
        return (y - B - self.y_mu[A][:, None]) / self.y_sd[A][:, None]

    def inv_b(self, p, A, B):
        return p * self.y_sd[A][:, None] + self.y_mu[A][:, None] + B


def _loader(X, Y, A, B, sc, cfg, shuffle, hi_thr, lo_thr):
    from torch.utils.data import TensorDataset, DataLoader
    Xt = torch.tensor(sc.tx(X, A), dtype=torch.float32)
    Yt = torch.tensor(sc.ty_b(Y, A, B), dtype=torch.float32)
    At = torch.tensor(A, dtype=torch.long)
    Hi = torch.tensor(Y >= hi_thr[A][:, None], dtype=torch.bool)
    Lo = torch.tensor(Y < lo_thr[A][:, None], dtype=torch.bool)
    return DataLoader(TensorDataset(Xt, Yt, At, Hi, Lo), batch_size=cfg.batch_size,
                      shuffle=shuffle, drop_last=False)


# ============================================================ 폴드 실행
def run_fold(fold, tcfg, ablation, seed, splits=("val", "cal", "test")):
    torch.manual_seed(seed); np.random.seed(seed)
    feats = T.FEATURES
    fds = [(i, FoldData(fold, a, seq_len=tcfg.seq_len, max_h=tcfg.pred_len, features=feats,
                        lag_map=tcfg.lag_map)) for i, a in enumerate(AGE_GROUPS)]
    rbs = {i: RidgeBase(fd, ALPHA[fold.fold_id]) for i, fd in fds}

    def gather(split):
        Xs, Ys, As, Bs = [], [], [], []
        for i, fd in fds:
            o, X, Y = rbs[i].tr if split == "train" else rbs[i].va
            if len(o) == 0:
                continue
            Xs.append(X); Ys.append(Y); As.append(np.full(len(o), i))
            Bs.append(rbs[i].train_oos if split == "train" else rbs[i].at(X, "val"))
        return [np.concatenate(z) for z in (Xs, Ys, As, Bs)]

    Xtr, Ytr, Atr, Btr = gather("train")
    Xva, Yva, Ava, Bva = gather("val")
    sc = LinScaler(Xtr, Ytr, Atr, len(AGE_GROUPS), Btr, feats)
    hi_thr = np.zeros(len(AGE_GROUPS)); lo_thr = np.zeros(len(AGE_GROUPS))
    for a in range(len(AGE_GROUPS)):
        m = Atr == a
        hi_thr[a] = np.quantile(Ytr[m], tcfg.peak_area_threshold)
        lo_thr[a] = np.quantile(Ytr[m], 0.5)
    dl_tr = _loader(Xtr, Ytr, Atr, Btr, sc, tcfg, True, hi_thr, lo_thr)
    dl_va = _loader(Xva, Yva, Ava, Bva, sc, tcfg, False, hi_thr, lo_thr)

    model, mc = build_model(tcfg, ablation, len(AGE_GROUPS), feats)

    # ---------- 사전학습 (train._run_fold_impl 과 같은 절차, 마지막 발표값 앵커) ----------
    groups = None
    if tcfg.pretrain and ablation.get("pretrain", True):
        te_start = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
        for src in ablation.get("pretrain_sources", ["hk", "us"]):
            d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{src}.csv", parse_dates=["date"])
            d = d[d["date"] < te_start]
            d = _rescale_to_fold(d, Ytr)
            pw = _pw(d, tcfg, feats)
            if pw is None:
                continue
            Xp, Yp = pw
            scp = T.Scaler(Xp, Yp, np.zeros(len(Xp), dtype=int), 1, tcfg.log_target, tcfg.anchor, feats)
            n = len(Xp); cut = int(n * 0.85)
            perm = np.random.default_rng(seed).permutation(n)
            Xp, Yp = Xp[perm], Yp[perm]
            Ap = np.zeros(n, dtype=int)
            phi = np.array([np.quantile(Yp[:cut], tcfg.peak_area_threshold)])
            plo = np.array([np.quantile(Yp[:cut], 0.5)])
            dlp_tr = T.to_loader(Xp[:cut], Yp[:cut], Ap[:cut], scp, tcfg, True, phi, plo)
            dlp_va = T.to_loader(Xp[cut:], Yp[cut:], Ap[cut:], scp, tcfg, False, phi, plo)
            run_epochs(model, dlp_tr, dlp_va, mc, tcfg, tcfg.pretrain_epochs, tcfg.pretrain_lr, 25)
        bb = [model.cross_var, model.embed, model.mixer, model.encoder]
        for m in bb:
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = False
        run_epochs(model, dl_tr, dl_va, mc, tcfg, tcfg.freeze_epochs, tcfg.lr, tcfg.freeze_epochs)
        for m in bb:
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = True
        groups = [
            {"params": [p for m in bb if m is not None for p in m.parameters()],
             "lr_mult": tcfg.backbone_lr_mult},
            {"params": [p for n_, p in model.named_parameters()
                        if not any(n_.startswith(k) for k in ["cross_var", "embed", "mixer", "encoder"])],
             "lr_mult": 1.0},
        ]
    run_epochs(model, dl_tr, dl_va, mc, tcfg, tcfg.epochs, tcfg.lr, tcfg.patience, groups)

    model.eval(); rows = []
    for split in splits:
        for ai, fd in fds:
            for h in range(1, tcfg.pred_len + 1):
                t_list, tau_list = fd.test_targets(h, split)
                if len(t_list) == 0:
                    continue
                Xte = fd.window_at(t_list)
                Aidx = np.full(len(Xte), ai, dtype=int)
                B = rbs[ai].at(Xte, split)
                Xt = torch.tensor(sc.tx(Xte, Aidx), dtype=torch.float32).to(DEVICE)
                At = torch.tensor(Aidx, dtype=torch.long, device=DEVICE)
                with torch.no_grad():
                    p = model(patchify(Xt, tcfg.patch_len, tcfg.stride), At).cpu().numpy()
                yp = np.clip(sc.inv_b(p, Aidx, B)[:, h - 1], 0, tcfg.clip_mult * np.nanmax(fd.y_train))
                yb = np.clip(B[:, h - 1], 0, None)
                rows += [dict(fold=fold.fold_id, age_group=fd.age, horizon=h, target_idx=int(a),
                              split=split, date=pd.Timestamp(d), y_true=float(b), y_pred=float(c),
                              y_base=float(e), seed=seed)
                         for a, d, b, c, e in zip(tau_list, fd.dates[tau_list], fd.y[tau_list], yp, yb)]
    return rows


# ============================================================ 두 번째 설계: 게이트 선형 보조
# (docs/protocol_1010_linanchor.md §5) 앵커는 마지막 발표값 그대로. Ridge 가 예측한 변화량 zr 을
# 기존 타깃과 같은 표준화 공간에서 (a) 문맥 벡터와 (b) 출력에 0 초기화 경로로 더한다.
import torch.nn as nn
from models import PeakAwarePatchTST, peak_features


class GatePP(PeakAwarePatchTST):
    """입력 마지막 H 채널(마지막 시점)에 zr 을 싣는다. 초기 상태는 PeakAwarePatchTST 와 같다."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.nf, H = cfg.in_features, cfg.pred_len
        self.zr_proj = nn.Linear(H, cfg.d_model)
        nn.init.zeros_(self.zr_proj.weight); nn.init.zeros_(self.zr_proj.bias)
        self.zr_gate = nn.Parameter(torch.zeros(H))

    def forward(self, x, age_idx=None):
        cfg = self.cfg
        zr = x[:, -1, -1, self.nf:]
        x = x[..., :self.nf]
        if self.cross_var is not None:
            x = self.cross_var(x)
        z = self.encoder(self.posenc(self.mixer(self.embed(x))))
        pooled = self.pool(z, x_patches=x)
        if cfg.peak_residual_weight > 0:
            pf = peak_features(z, x, cfg.delta_ili_idx)
            pooled = pooled + cfg.peak_residual_weight * (0.3 if cfg.use_peak_preserving_pool else 1.0) * pf
        ctx = [pooled]
        if cfg.use_phase_injection and cfg.phase_feat_indices:
            ctx.append(x[:, -1, :, cfg.phase_feat_indices].mean(1))
        if self.age_emb is not None and age_idx is not None:
            ctx.append(self.age_emb(age_idx))
        h = self.ctx_proj(torch.cat(ctx, -1)) if self.ctx_proj is not None else pooled
        h = h + self.zr_proj(zr)
        self._alarm_logits = self.alarm(h) if self.alarm is not None else None
        return self.head(h) * self.out_scale + self.peak_alpha * self.peak_branch(h) + self.zr_gate * zr


def _aug(Xs, ZR, L):
    """표준화된 창 (N,L,F) 뒤에 zr 채널 H 개를 붙인다 (마지막 시점에만 값)."""
    E = np.zeros((len(Xs), L, ZR.shape[1]), dtype=float)
    E[:, -1, :] = ZR
    return np.concatenate([Xs, E], -1)


def _loader_g(Xa, Yt, A, Y, cfg, shuffle, hi_thr, lo_thr):
    from torch.utils.data import TensorDataset, DataLoader
    T_ = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    Hi = torch.tensor(Y >= hi_thr[A][:, None], dtype=torch.bool)
    Lo = torch.tensor(Y < lo_thr[A][:, None], dtype=torch.bool)
    return DataLoader(TensorDataset(T_(Xa), T_(Yt), T_(A, torch.long), Hi, Lo),
                      batch_size=cfg.batch_size, shuffle=shuffle, drop_last=False)


def run_fold_gate(fold, tcfg, ablation, seed, splits=("val", "cal", "test")):
    torch.manual_seed(seed); np.random.seed(seed)
    feats, L, H = T.FEATURES, tcfg.seq_len, tcfg.pred_len
    fds = [(i, FoldData(fold, a, seq_len=L, max_h=H, features=feats, lag_map=tcfg.lag_map))
           for i, a in enumerate(AGE_GROUPS)]
    rbs = {i: RidgeBase(fd, ALPHA[fold.fold_id]) for i, fd in fds}

    def gather(split):
        Xs, Ys, As, Bs = [], [], [], []
        for i, fd in fds:
            o, X, Y = rbs[i].tr if split == "train" else rbs[i].va
            if len(o) == 0:
                continue
            Xs.append(X); Ys.append(Y); As.append(np.full(len(o), i))
            Bs.append(rbs[i].train_oos if split == "train" else rbs[i].at(X, "val"))
        return [np.concatenate(z) for z in (Xs, Ys, As, Bs)]

    Xtr, Ytr, Atr, Btr = gather("train")
    Xva, Yva, Ava, Bva = gather("val")
    sc = T.Scaler(Xtr, Ytr, Atr, len(AGE_GROUPS), False, True, feats)     # 기존 anchored 스케일러
    hi_thr = np.zeros(len(AGE_GROUPS)); lo_thr = np.zeros(len(AGE_GROUPS))
    for a in range(len(AGE_GROUPS)):
        m = Atr == a
        hi_thr[a] = np.quantile(Ytr[m], tcfg.peak_area_threshold)
        lo_thr[a] = np.quantile(Ytr[m], 0.5)

    def mk(X, Y, A, B, shuffle):
        Xa = _aug(sc.tx(X, A), sc.ty(B, A, X), L)
        return _loader_g(Xa, sc.ty(Y, A, X), A, Y, tcfg, shuffle, hi_thr, lo_thr)

    dl_tr, dl_va = mk(Xtr, Ytr, Atr, Btr, True), mk(Xva, Yva, Ava, Bva, False)
    _, mc = build_model(tcfg, ablation, len(AGE_GROUPS), feats)
    model = GatePP(mc).to(DEVICE)

    groups = None
    if tcfg.pretrain and ablation.get("pretrain", True):
        te_start = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
        for src in ablation.get("pretrain_sources", ["hk", "us"]):
            d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{src}.csv", parse_dates=["date"])
            d = d[d["date"] < te_start]
            d = _rescale_to_fold(d, Ytr)
            pw = _pw(d, tcfg, feats)
            if pw is None:
                continue
            Xp, Yp = pw
            Ap = np.zeros(len(Xp), dtype=int)
            scp = T.Scaler(Xp, Yp, Ap, 1, tcfg.log_target, tcfg.anchor, feats)
            n = len(Xp); cut = int(n * 0.85)
            perm = np.random.default_rng(seed).permutation(n)
            Xp, Yp = Xp[perm], Yp[perm]
            phi = np.array([np.quantile(Yp[:cut], tcfg.peak_area_threshold)])
            plo = np.array([np.quantile(Yp[:cut], 0.5)])
            Xpa = _aug(scp.tx(Xp, Ap), np.zeros((n, H)), L)                # 사전학습 동안 zr = 0
            Ypt = scp.ty(Yp, Ap, Xp)
            dlp_tr = _loader_g(Xpa[:cut], Ypt[:cut], Ap[:cut], Yp[:cut], tcfg, True, phi, plo)
            dlp_va = _loader_g(Xpa[cut:], Ypt[cut:], Ap[cut:], Yp[cut:], tcfg, False, phi, plo)
            run_epochs(model, dlp_tr, dlp_va, mc, tcfg, tcfg.pretrain_epochs, tcfg.pretrain_lr, 25)
        bb = [model.cross_var, model.embed, model.mixer, model.encoder]
        for m in bb:
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = False
        run_epochs(model, dl_tr, dl_va, mc, tcfg, tcfg.freeze_epochs, tcfg.lr, tcfg.freeze_epochs)
        for m in bb:
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = True
        groups = [
            {"params": [p for m in bb if m is not None for p in m.parameters()],
             "lr_mult": tcfg.backbone_lr_mult},
            {"params": [p for n_, p in model.named_parameters()
                        if not any(n_.startswith(k) for k in ["cross_var", "embed", "mixer", "encoder"])],
             "lr_mult": 1.0},
        ]
    run_epochs(model, dl_tr, dl_va, mc, tcfg, tcfg.epochs, tcfg.lr, tcfg.patience, groups)

    model.eval(); rows = []
    for split in splits:
        for ai, fd in fds:
            for h in range(1, H + 1):
                t_list, tau_list = fd.test_targets(h, split)
                if len(t_list) == 0:
                    continue
                Xte = fd.window_at(t_list)
                Aidx = np.full(len(Xte), ai, dtype=int)
                B = rbs[ai].at(Xte, split)
                Xa = _aug(sc.tx(Xte, Aidx), sc.ty(B, Aidx, Xte), L)
                Xt = torch.tensor(Xa, dtype=torch.float32).to(DEVICE)
                At = torch.tensor(Aidx, dtype=torch.long, device=DEVICE)
                with torch.no_grad():
                    p = model(patchify(Xt, tcfg.patch_len, tcfg.stride), At).cpu().numpy()
                yp = np.clip(sc.inv_y(p, Aidx, Xte)[:, h - 1], 0, tcfg.clip_mult * np.nanmax(fd.y_train))
                yb = np.clip(B[:, h - 1], 0, None)
                rows += [dict(fold=fold.fold_id, age_group=fd.age, horizon=h, target_idx=int(a),
                              split=split, date=pd.Timestamp(d), y_true=float(b), y_pred=float(c),
                              y_base=float(e), seed=seed)
                         for a, d, b, c, e in zip(tau_list, fd.dates[tau_list], fd.y[tau_list], yp, yb)]
    g = model.zr_gate.detach().cpu().numpy()
    print(f"     gate {fold.fold_id} seed={seed}: {np.round(g, 3).tolist()}", flush=True)
    return rows


def run(variant, conds, proto="P1b_realtime", seeds=(0, 1, 2), folds=None, tag="", mode="resid"):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[variant]
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    pre = "pplin" if mode == "resid" else "ppgate"
    fam = f"{pre}_{variant}"
    out_p = RES / (f"preds_linanchor_{proto}_{variant}{tag}.csv" if mode == "resid"
                   else f"preds_lingate_{proto}_{variant}{tag}.csv")
    fold_fn = run_fold if mode == "resid" else run_fold_gate
    done = pd.read_csv(out_p) if out_p.exists() else pd.DataFrame()
    have = set(zip(done.condition, done.seed, done.fold)) if len(done) else set()
    parts = [done] if len(done) else []
    cmap = dict(conditions())
    fl = [f for f in make_folds(nested=True) if folds is None or f.fold_id in folds]
    t0 = time.time()
    for c in conds:
        tcfg = TrainConfig(**{**tkw, **t_extra, "protocol": proto, "nested_folds": True, **cmap[c]})
        for seed in seeds:
            for f in fl:
                if (c, seed, f.fold_id) in have:
                    continue
                df = pd.DataFrame(fold_fn(f, tcfg, ablation, seed))
                df["family"] = fam; df["condition"] = c; df["protocol"] = proto
                parts.append(df)
                pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
                v = df[df.split == "val"]
                print(f"  >> {fam} {c:15s} seed={seed} {f.fold_id} valMAE={np.abs(v.y_pred - v.y_true).mean():.3f} "
                      f"(ridge {np.abs(v.y_base - v.y_true).mean():.3f}) {time.time() - t0:.0f}s", flush=True)


def check_ridge(proto="P1b_realtime"):
    """보정·테스트 기준점이 Ridge-AT@strict 예측과 같은지 확인 (성능은 보지 않는다)."""
    ref = pd.read_csv(RES / f"preds_baselines_{proto}_strict.csv")
    ref = ref[ref.model == "ridge_anchor_tuned@strict"]
    tcfg = TrainConfig(protocol=proto, nested_folds=True)
    worst = 0.0
    for f in make_folds(nested=True):
        for age in AGE_GROUPS:
            fd = FoldData(f, age, seq_len=16, lag_map=tcfg.lag_map)
            rb = RidgeBase(fd, ALPHA[f.fold_id])
            for split in ("cal", "test"):
                for h in range(1, 5):
                    t, tau = fd.test_targets(h, split)
                    if not len(t):
                        continue
                    b = np.clip(rb.at(fd.window_at(t), split)[:, h - 1], 0, None)
                    r = ref[(ref.fold == f.fold_id) & (ref.age_group == age) & (ref.horizon == h) &
                            (ref.split == split)].set_index("target_idx").loc[tau, "y_pred"].values
                    worst = max(worst, float(np.abs(b - r).max()))
    print(f"Ridge 기준점 vs Ridge-AT@strict 최대 차이 = {worst:.2e}")
    return worst


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check_ridge()
    else:
        variant = sys.argv[1]
        conds = sys.argv[2].split(",")
        seeds = tuple(int(s) for s in sys.argv[3].split(","))
        folds = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] != "all" else None
        tag = sys.argv[5] if len(sys.argv) > 5 else ""
        mode = sys.argv[6] if len(sys.argv) > 6 else "resid"
        run(variant, conds, seeds=seeds, folds=folds, tag=tag, mode=mode)
