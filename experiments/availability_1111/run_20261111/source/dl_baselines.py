"""딥러닝 베이스라인 (설계서 §5 Tier 2). 동일 하네스·동일 스케일러·동일 폴드."""
import sys, math, copy, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from dataset import FoldData, FEATURES, AGE_GROUPS, MAX_H
from splits import make_folds
from train import (TrainConfig, Scaler, collect, to_loader, DEVICE, RES, _pw, BASE,
                   peak_aware_loss, compute_loss)
REVIN_TGT = FEATURES.index("ili")
from models import patchify

F_IN = len(FEATURES)


# ------------------------------------------------------------------ DLinear
class MovingAvg(nn.Module):
    def __init__(self, k=25):
        super().__init__(); self.k = k
        self.avg = nn.AvgPool1d(k, stride=1, padding=0)
    def forward(self, x):                    # (B,L,C)
        f = x[:, :1].repeat(1, (self.k - 1) // 2, 1)
        b = x[:, -1:].repeat(1, self.k // 2, 1)
        z = torch.cat([f, x, b], 1).permute(0, 2, 1)
        return self.avg(z).permute(0, 2, 1)


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, c_in=F_IN, kernel=13, **kw):
        super().__init__()
        self.dec = MovingAvg(kernel)
        self.lin_s = nn.Linear(seq_len * c_in, pred_len)
        self.lin_t = nn.Linear(seq_len * c_in, pred_len)
    def forward(self, x, age=None):          # (B,L,C)
        t = self.dec(x); s = x - t
        B = x.size(0)
        return self.lin_s(s.reshape(B, -1)) + self.lin_t(t.reshape(B, -1))


class NLinear(nn.Module):
    def __init__(self, seq_len, pred_len, c_in=F_IN, **kw):
        super().__init__()
        self.lin = nn.Linear(seq_len * c_in, pred_len)
        self.ref = REVIN_TGT
    def forward(self, x, age=None):
        last = x[:, -1:, self.ref]
        z = x - x[:, -1:, :]
        return self.lin(z.reshape(x.size(0), -1)) + last


# ------------------------------------------------------------------ RNN
class LSTMBaseline(nn.Module):
    def __init__(self, seq_len, pred_len, c_in=F_IN, hidden=64, layers=2, dropout=0.2, **kw):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, pred_len))
    def forward(self, x, age=None):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class GRUBaseline(LSTMBaseline):
    def __init__(self, seq_len, pred_len, c_in=F_IN, hidden=64, layers=2, dropout=0.2, **kw):
        nn.Module.__init__(self)
        self.rnn = nn.GRU(c_in, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, pred_len))


# ------------------------------------------------------- vanilla PatchTST
class VanillaPatchTST(nn.Module):
    """표준 PatchTST: 선형 패치 임베딩 + Transformer 인코더 + flatten head + instance norm.
    peak-aware 요소 일절 없음 — 논문 주장의 핵심 대조군."""
    def __init__(self, seq_len, pred_len, c_in=F_IN, patch_len=4, stride=1,
                 d_model=64, n_heads=4, n_layers=3, ff=64, dropout=0.2, **kw):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        P = (seq_len - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len * c_in, d_model)
        self.pos = nn.Parameter(torch.randn(1, P, d_model) * 0.02)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout,
                                       batch_first=True, activation="gelu"), n_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(P * d_model, pred_len)
        self.ref = REVIN_TGT
    def forward(self, x, age=None):          # (B,L,C)
        mu = x.mean(1, keepdim=True); sd = x.std(1, keepdim=True) + 1e-5
        xn = (x - mu) / sd
        p = patchify(xn, self.patch_len, self.stride)          # (B,P,pl,C)
        B, P = p.shape[0], p.shape[1]
        z = self.enc(self.drop(self.embed(p.reshape(B, P, -1)) + self.pos))
        out = self.head(z.reshape(B, -1))
        return out * sd[:, 0, self.ref:self.ref+1] + mu[:, 0, self.ref:self.ref+1]


ARCH = {
    "dlinear": DLinear, "nlinear": NLinear,
    "lstm": LSTMBaseline, "gru": GRUBaseline,
    "patchtst_vanilla": VanillaPatchTST,
}



def _fit(model, dl_tr, dl_va, tcfg, epochs, lr, patience, groups=None):
    """학습 루프. groups가 없으면 이 파일의 기존 루프와 동일하게 동작한다."""
    opt = torch.optim.AdamW(groups or model.parameters(), lr=lr, weight_decay=tcfg.weight_decay)
    best, bstate, bad = np.inf, None, 0
    for ep in range(epochs):
        f = min(1.0, (ep + 1) / max(1, tcfg.warmup))
        for g in opt.param_groups:
            g["lr"] = lr * f * (0.5 * (1 + math.cos(math.pi * min(1., ep / epochs)))
                                if ep >= tcfg.warmup else 1.0) * g.get("lr_mult", 1.0)
        model.train()
        for Xb, Yb, Ab, Hb, Lb in dl_tr:
            Xb, Yb = Xb.to(DEVICE), Yb.to(DEVICE)
            opt.zero_grad()
            pred = model(Xb)
            loss = compute_loss(pred, Yb, tcfg, Hb.to(DEVICE), Lb.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); s, n = 0., 0
        with torch.no_grad():
            for Xb, Yb, *_ in dl_va:
                Xb, Yb = Xb.to(DEVICE), Yb.to(DEVICE)
                s += float((model(Xb) - Yb).abs().mean()) * len(Xb); n += len(Xb)
        v = s / max(n, 1)
        if v < best - 1e-5: best, bstate, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    if bstate: model.load_state_dict(bstate)


# 사전학습 후 처음 몇 에폭 동안 고정할 '백본'. 순환층이 있는 모델만 해당한다.
# DLinear·NLinear는 선형층뿐이라 고정할 표현층이 없으므로 전체를 미세조정한다.
BACKBONE = {"lstm": "rnn", "gru": "rnn"}


def _pretrain(model, name, fds, Ytr, tcfg, seed, dl_tr, dl_va):
    """다국가 코퍼스 사전학습 (리뷰 대응 R2, 2026-10-02).

    PP-Former(train._run_fold_impl)와 같은 절차를 비교모델에 준다.
      · 코퍼스 data/panel/pretrain_{src}.csv, 폴드 테스트 시작일 이전으로 절단
      · ILI 스케일을 그 폴드 학습 구간 분위수에 맞춤(_rescale_to_fold, 누수 차단)
      · 발표 지연 시프트를 미세조정과 같게 적용(_pw)
      · 사전학습 에폭·학습률·조기종료 인내 = PP-Former와 같음
      · 미세조정: 백본 고정 freeze_epochs → 백본 학습률 × backbone_lr_mult 로 해제
    반환: 미세조정 본 학습에 쓸 param_groups (백본이 없으면 None)."""
    from train import _rescale_to_fold
    te_start = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
    for src in getattr(tcfg, "pretrain_sources", ["multi"]):
        d = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{src}.csv", parse_dates=["date"])
        d = _rescale_to_fold(d[d["date"] < te_start], Ytr)
        pw = _pw(d, tcfg, FEATURES)
        if pw is None: continue
        Xp, Yp = pw
        scp = Scaler(Xp, Yp, np.zeros(len(Xp), dtype=int), 1, tcfg.log_target, tcfg.anchor)
        n = len(Xp); cut = int(n * 0.85)
        perm = np.random.default_rng(seed).permutation(n)
        Xp, Yp = Xp[perm], Yp[perm]
        Ap = np.zeros(n, dtype=int)
        phi = np.array([np.quantile(Yp[:cut], tcfg.peak_area_threshold)])
        plo = np.array([np.quantile(Yp[:cut], 0.5)])
        _fit(model, to_loader(Xp[:cut], Yp[:cut], Ap[:cut], scp, tcfg, True, phi, plo),
             to_loader(Xp[cut:], Yp[cut:], Ap[cut:], scp, tcfg, False, phi, plo),
             tcfg, tcfg.pretrain_epochs, tcfg.pretrain_lr, 25)
    bb = BACKBONE.get(name)
    if bb is None:
        return None
    mod = getattr(model, bb)
    for p in mod.parameters(): p.requires_grad = False
    _fit(model, dl_tr, dl_va, tcfg, tcfg.freeze_epochs, tcfg.lr, tcfg.freeze_epochs)
    for p in mod.parameters(): p.requires_grad = True
    ids = {id(p) for p in mod.parameters()}
    return [{"params": list(mod.parameters()), "lr_mult": tcfg.backbone_lr_mult},
            {"params": [p for p in model.parameters() if id(p) not in ids], "lr_mult": 1.0}]


def train_eval(name, fold, tcfg, seed, splits=("test",)):
    """splits: 예측을 산출할 구간. 사후보정(posthoc.py)을 위해 'cal'/'val'도 뽑을 수 있다."""
    torch.manual_seed(seed); np.random.seed(seed)
    lm = tcfg.lag_map
    fds = [(i, FoldData(fold, a, seq_len=tcfg.seq_len, max_h=tcfg.pred_len, lag_map=lm))
           for i, a in enumerate(AGE_GROUPS)]
    tr, va = collect(fds, "train"), collect(fds, "val")
    if tr is None or va is None: return []
    Xtr, Ytr, Atr = tr; Xva, Yva, Ava = va
    n_grp = len(AGE_GROUPS)
    # JAEHONG Major 2: PP-Former A3/A4와 같은 한국+외부 1:1 공동 미세조정
    # (train._run_fold_impl 의 _joint_src 블록과 같은 절단·정규화·표본추출 규칙).
    if getattr(tcfg, "joint_src", None):
        from train import _rescale_to_fold
        te_start_j = pd.Timestamp(fds[0][1].df.loc[fds[0][1].te_idx[0], "date"])
        dj = pd.read_csv(BASE / "data" / "panel" / f"pretrain_{tcfg.joint_src}.csv", parse_dates=["date"])
        dj = _rescale_to_fold(dj[dj["date"] < te_start_j], Ytr)
        pwj = _pw(dj, tcfg, FEATURES)
        if pwj is not None:
            Xj, Yj = pwj
            k = min(len(Xj), int(getattr(tcfg, "joint_ratio", 1.0) * len(Xtr)))
            sel = np.random.default_rng(seed + 991).choice(len(Xj), size=k, replace=False)
            Xtr = np.concatenate([Xtr, Xj[sel]]); Ytr = np.concatenate([Ytr, Yj[sel]])
            Atr = np.concatenate([Atr, np.full(k, n_grp, dtype=Atr.dtype)])
            n_grp += 1
    sc = Scaler(Xtr, Ytr, Atr, n_grp, tcfg.log_target, tcfg.anchor)
    # 구간 마스크(고/저 ILI)는 **손실 종류와 무관하게 항상** 학습 구간 분위수로 계산해
    # loader에 전달한다. 손실 간 유일한 차이가 목적함수 형태뿐이도록 하기 위함이다.
    hi = np.zeros(n_grp); lo = np.zeros(n_grp)
    for a in range(n_grp):
        m = Atr == a
        if m.sum() == 0: continue
        hi[a] = np.quantile(Ytr[m], tcfg.peak_area_threshold)
        lo[a] = np.quantile(Ytr[m], 0.5)
    dl_tr = to_loader(Xtr, Ytr, Atr, sc, tcfg, True, hi, lo)
    dl_va = to_loader(Xva, Yva, Ava, sc, tcfg, False, hi, lo)

    model = ARCH[name](seq_len=tcfg.seq_len, pred_len=tcfg.pred_len,
                       c_in=len(FEATURES)).to(DEVICE)
    groups = None
    if getattr(tcfg, "dl_pretrain", False):
        groups = _pretrain(model, name, fds, Ytr, tcfg, seed, dl_tr, dl_va)
    _fit(model, dl_tr, dl_va, tcfg, tcfg.epochs, tcfg.lr, tcfg.patience, groups)

    # JAEHONG Major 1/2: 딥 비교군도 F5 가중치를 저장해 전향 평가에서 동결 비교군으로 쓴다.
    import os
    if fold.fold_id == "F5" and os.environ.get("INFLU_SAVE_F5") and getattr(tcfg, "save_tag", None):
        out = BASE / "checkpoints" / "F5_dl"; out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=model.state_dict(), name=name, scaler=sc, feats=list(FEATURES),
                        ymax={fd.age: float(np.nanmax(fd.y_train)) for _, fd in fds},
                        tcfg={k: v for k, v in vars(tcfg).items()
                              if isinstance(v, (str, int, float, bool, list, tuple, type(None)))}),
                   out / f"{tcfg.save_tag}__s{seed}.pt")

    model.eval(); rows = []
    for split in splits:
        for ai, fd in fds:
            for h in range(1, tcfg.pred_len + 1):
                t_list, tau_list = fd.test_targets(h, split)
                if len(t_list) == 0: continue
                Xte = fd.window_at(t_list)
                Aidx = np.full(len(Xte), ai, dtype=int)
                Xt = torch.tensor(sc.tx(Xte, Aidx), dtype=torch.float32).to(DEVICE)
                with torch.no_grad():
                    p = model(Xt).cpu().numpy()
                yp = np.clip(sc.inv_y(p, Aidx, Xte)[:, h - 1], 0,
                             tcfg.clip_mult * np.nanmax(fd.y_train))
                rows += [dict(model=name, fold=fold.fold_id, age_group=fd.age, horizon=h,
                              target_idx=int(a), split=split, date=pd.Timestamp(d),
                              y_true=float(b), y_pred=float(c), seed=seed)
                         for a, d, b, c in zip(tau_list, fd.dates[tau_list], fd.y[tau_list], yp)]
    return rows


def main(names=None, seeds=(0, 1, 2), base_cfg=None, suffix="", splits=("test",), save=True):
    names = names or list(ARCH)
    tcfg = TrainConfig(**(base_cfg or {}))
    rows, t0 = [], time.time()
    for name in names:
        for seed in seeds:
            for fold in make_folds(nested=getattr(tcfg, "nested_folds", False)):
                r = train_eval(name, fold, tcfg, seed, splits)
                for x in r: x["model"] = name + suffix
                rows += r
        print(f"  [{name}{suffix}] 완료 ({time.time()-t0:.0f}s, 누적 {len(rows)})")
    df = pd.DataFrame(rows)
    if save:
        out = RES / f"preds_dl_baselines{suffix or ''}.csv"
        df.to_csv(out, index=False)
        print(f"저장 → {out.name} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    sd = tuple(int(s) for s in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2)
    main(ns, sd)
