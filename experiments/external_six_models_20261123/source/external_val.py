"""외부 검증 (리뷰 §5) — 다국가 ILI 감시자료에서 **손실 비교를 독립 복제**한다.

문제
  기존 원고의 근거는 한국 KDCA 1개 감시체계뿐이고, 통계 단위도 (계열×시드)였다.
  계열 간 편향 상관이 0.78~0.93이므로 유효 표본은 3~4에 가까웠다.

해결
  data/panel/pretrain_multi.csv 는 지금까지 **사전학습 코퍼스로만** 쓰였지만,
  실제로는 서로 다른 감시체계 26개(유럽 ECDC·미국 ILINet·홍콩·일본)의 독립 시계열이다.
  각 국가에서 같은 프로토콜·같은 백본으로 손실을 비교하면 **국가가 복제 단위**가 된다.
  → n≈20의 독립 표본에서 국가 단위 대응검정이 가능하다 (리뷰 §5·§6 동시 해결).

설계 (한국 본실험과 동일 원칙)
  시즌 = W36~이듬해 W35, COVID 억제기(2020-W14~2022-W22) 제외
  분할 = train / tune(조기종료) / cal(작동점·보정 전용) / test  ← 마지막 4시즌
  프로토콜 = P1 실시간 (ILI 1주·검출률 2주 지연)
  백본 = DLinear 고정 (계열 효과를 상수로 두고 손실 효과만 본다)
  손실 = mse / weight_hi / asym_mse / pinball90 / proposed  (λ 사전 고정)

기온 변수는 외부 코퍼스에 없으므로 ILI·검출률·달력 피처만 사용한다
(한국 실험과 피처가 다르므로 절대 성능은 비교하지 않고, **손실 간 차이**만 비교한다).
"""
import os
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
from dl_baselines import DLinear
import losses as LOSSES
from train import RES, BASE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
L, H = 16, 4
FEATS = ["ili", "delta_ili", "detection_rate", "week_sin", "week_cos", "days_since_peak",
         "ili_lag1", "ili_lag2", "ili_lag3", "detection_rate_lag1", "detection_rate_lag2"]
# D19 (2026-09-21): 검출률 지연은 환경변수 EXT_DR_LAG로 고른다.
#   1 = 실제 공개 패턴 (주 결과),  2 = 기존 보수적 가정 (민감도).
#   기본값을 2로 두어 예전 결과 파일이 그대로 재현되게 한다.
_DR_LAG = int(os.environ.get("EXT_DR_LAG", "2"))
LAGS = {"ili": 1, "delta_ili": 1, "days_since_peak": 1, "ili_lag1": 1, "ili_lag2": 1,
        "ili_lag3": 1, "detection_rate": _DR_LAG, "detection_rate_lag1": _DR_LAG,
        "detection_rate_lag2": _DR_LAG}
MIN_SEASON_WEEKS = 25
TARGET_FAR = 0.15
CONDS = [("A_mse", "mse", 0.0), ("weight_hi_L2", "weight_hi", 2.0),
         ("asym_mse_L2", "asym_mse", 2.0), ("C_pinball90", "pinball", 0.0),
         ("proposed_L2", "proposed", 2.0)]


class Cfg:
    amp_weight = 0.0; slope_weight = 0.10; overestimate_weight = 0.3
    delta_loss_weight = 0.0; focal_gamma = 1.0
    def __init__(self, lam=0.0, q=0.9):
        self.peak_area_weight = lam; self.pinball_q = q


# ------------------------------------------------------------------ 데이터
def country_frames(min_seasons=4):
    d = pd.read_csv(BASE / "data" / "panel" / "pretrain_multi.csv", parse_dates=["date"])
    iso = d.date.dt.isocalendar()
    d["iy"] = iso.year.astype(int); d["iw"] = iso.week.astype(int)
    d["season"] = np.where(d.iw >= 36, d.iy, d.iy - 1)
    cov = (((d.iy > 2020) | ((d.iy == 2020) & (d.iw >= 14)))
           & ((d.iy < 2022) | ((d.iy == 2022) & (d.iw <= 22))))
    d["ok"] = d.ili.notna() & ~cov
    out = {}
    for c, g in d.groupby("country"):
        g = g.sort_values("date").reset_index(drop=True)
        cnt = g[g.ok].groupby("season").size()
        seasons = [int(s) for s in cnt[cnt >= MIN_SEASON_WEEKS].index]
        if len(seasons) < min_seasons:
            continue
        out[c] = (g, seasons)
    return out


def build(g, feats=FEATS):
    X = g[feats].to_numpy(float)
    for c, k in LAGS.items():          # 발표 지연 시프트 (protocol.P1_realtime과 동일 규칙)
        if c not in feats: continue
        j = feats.index(c); col = X[:, j].copy()
        X[k:, j] = col[:-k]; X[:k, j] = np.nan
    return X, g.ili.to_numpy(float), g.ok.to_numpy(bool), g.season.to_numpy(int)


def windows(X, y, ok, season, pool, maxlag=2):
    o = []
    for t in range(L - 1 + maxlag, len(y) - H):
        if not ok[t - L + 1 - maxlag:t + 1].all(): continue
        tg = list(range(t + 1, t + 1 + H))
        if not all(ok[j] for j in tg): continue
        if not all(season[j] in pool for j in tg): continue
        o.append(t)
    if not o:
        return None
    o = np.array(o)
    Xw = np.stack([X[t - L + 1:t + 1] for t in o])
    return o, Xw, np.stack([y[t + 1:t + 1 + H] for t in o])


# ------------------------------------------------------------------ 학습
def fit(country, g, seasons, loss_name, lam, q, seed, epochs=400, patience=40,
        base_name=None, posthoc=True):
    base_name = base_name or loss_name
    te_s, cal_s, va_s = seasons[-1], seasons[-2], seasons[-3]
    tr_s = set(seasons[:-3]) | {s for s in g.season.unique() if s not in seasons and s < va_s}
    if not tr_s:
        return None
    X, y, ok, season = build(g)
    # 결측 대체 중앙값은 **학습 시즌에서만** 산출한다.
    # 전체 계열(테스트 포함)에서 구하면 테스트 구간 정보가 입력 대체값에 새어든다.
    tr_mask = ok & np.isin(season, list(tr_s))
    med = np.nanmedian(X[tr_mask], 0) if tr_mask.any() else np.nanmedian(X[ok], 0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med[None, :])
    W = {k: windows(X, y, ok, season, p) for k, p in
         [("train", tr_s), ("val", {va_s}), ("cal", {cal_s}), ("test", {te_s})]}
    if any(W[k] is None for k in ("train", "val", "cal", "test")):
        return None
    ytr = y[np.isin(season, list(tr_s)) & ok]
    if len(ytr) < 30 or len(W["train"][0]) < 15:
        return None
    hi_thr, lo_thr = np.quantile(ytr, 0.85), np.quantile(ytr, 0.5)
    high_thr, alarm_thr = np.quantile(ytr, 0.90), np.quantile(ytr, 0.75)

    def prep(w):
        o, Xw, Y = w
        anc = Xw[:, -1, 0][:, None]
        return o, Xw, Y, Y - anc, anc
    P = {k: prep(W[k]) for k in W}
    mu, sd = P["train"][1].mean((0, 1)), P["train"][1].std((0, 1)) + 1e-8
    ymu, ysd = P["train"][3].mean(), P["train"][3].std() + 1e-8
    T = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32, device=DEVICE)
    TY = lambda A: torch.tensor((A - ymu) / ysd, dtype=torch.float32, device=DEVICE)

    torch.manual_seed(seed); np.random.seed(seed)
    model = DLinear(seq_len=L, pred_len=H, c_in=len(FEATS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    cfg = Cfg(lam, q); fn = LOSSES.get(loss_name)
    Xt, Yt = T(P["train"][1]), TY(P["train"][3])
    Hi = torch.tensor(P["train"][2] >= hi_thr, device=DEVICE)
    Lo = torch.tensor(P["train"][2] < lo_thr, device=DEVICE)
    Xv, Yv = T(P["val"][1]), TY(P["val"][3])
    best, bstate, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        fn(model(Xt), Yt, cfg, Hi, Lo).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = float((model(Xv) - Yv).abs().mean())
        if v < best - 1e-5:
            best, bstate, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    if bstate: model.load_state_dict(bstate)
    model.eval()

    def predict(k):
        o, Xw, Y, _, anc = P[k]
        with torch.no_grad():
            p = model(T(Xw)).cpu().numpy() * ysd + ymu + anc
        return o, np.clip(p, 0, 2 * np.nanmax(ytr)), Y

    def _fit_thr(pc, Yc):
        """보정 시즌에서 FAR=TARGET_FAR가 되는 임계 배수 (이분 탐색)."""
        lab_c = (Yc >= alarm_thr).ravel(); pc_f = pc.ravel()
        lo_m, hi_m = 0.2, 5.0
        for _ in range(40):
            mid = 0.5 * (lo_m + hi_m)
            far = ((pc_f >= alarm_thr * mid) & ~lab_c).sum() / max((~lab_c).sum(), 1)
            lo_m, hi_m = (mid, hi_m) if far > TARGET_FAR else (lo_m, mid)
        return 0.5 * (lo_m + hi_m)

    def _rows(cname, pc, Yc, pt, Yt_):
        """한 조건(원본 또는 사후보정판)의 호라이즌별 지표.
        작동점은 **해당 조건의 보정 시즌 예측**에서 다시 맞춘다 — 조건 간 FAR을 맞추기 위함."""
        tm = _fit_thr(pc, Yc)
        rr = []
        for h in range(1, H + 1):
            yt, yp = Yt_[:, h - 1], pt[:, h - 1]
            lab = yt >= alarm_thr
            m = yt >= high_thr
            r = dict(country=country, season=int(te_s), loss=loss_name, lam=lam, seed=seed,
                     horizon=h, n=len(yt), n_pos=int(lab.sum()), condition=cname,
                     mae=float(np.mean(np.abs(yp - yt))),
                     high_bias=float(np.mean(yp[m] - yt[m])) if m.any() else np.nan,
                     high_bias_rel=float(np.mean((yp[m] - yt[m]) / yt[m])) if m.any() else np.nan,
                     pte=float(abs(np.argmax(yp) - np.argmax(yt))),
                     pie_signed=float((yp.max() - yt.max()) / max(yt.max(), 1e-8)),
                     thr_mult=float(tm))
            if lab.std() > 0:
                r["auc"] = float(roc_auc_score(lab, yp))
                r["prauc"] = float(average_precision_score(lab, yp))
                for tag, a in (("fix", yp >= alarm_thr), ("mfar", yp >= alarm_thr * tm)):
                    tp = int((lab & a).sum()); fp = int((~lab & a).sum())
                    fn_ = int((lab & ~a).sum()); tn = int((~lab & ~a).sum())
                    r[f"rec_{tag}"] = tp / max(tp + fn_, 1)
                    r[f"far_{tag}"] = fp / max(fp + tn, 1)
            rr.append(r)
        return rr

    _, pc, Yc = predict("cal")
    o, pt, Yt_ = predict("test")
    rows = _rows(base_name, pc, Yc, pt, Yt_)

    # ---- 사후 보정 대조군 (리뷰 §1) — mse 모델에서만 파생, **재학습 없음**
    # 외부 복제에서도 "제안 손실의 이득이 단순 상향 이동으로 복제되는가"를 물어야 한다.
    # 보정 계수는 튜닝 시즌(val)에서만 추정하고 cal·test에 동일하게 적용한다.
    if posthoc and loss_name == "mse":
        _, pv, Yv_ = predict("val")
        yv, pv_f = Yv_.ravel(), pv.ravel()
        if len(yv) >= 8:
            d1 = float(np.mean(yv - pv_f))
            mhi = pv_f >= high_thr
            d2 = float(np.mean(yv[mhi] - pv_f[mhi])) if mhi.sum() >= 8 else d1
            a3, b3 = (np.polyfit(pv_f, yv, 1) if np.std(pv_f) > 1e-6 else (1.0, 0.0))
            tf = {
                "E1_shift":    lambda P: P + d1,
                "E2_shift_hi": lambda P: np.where(P >= high_thr, P + d2, P),
                "E3_linear":   lambda P: a3 * P + b3,
            }
            for cname, f in tf.items():
                rows += _rows(cname, np.clip(f(pc), 0, None), Yc,
                              np.clip(f(pt), 0, None), Yt_)
    return rows


def main(seeds=(0, 1, 2), conds=CONDS):
    frames = country_frames()
    print(f"대상 국가 {len(frames)}개: {sorted(frames)}", flush=True)
    out, t0 = [], time.time()
    for c, (g, seasons) in frames.items():
        for cname, ln, lam in conds:
            for sd in seeds:
                r = fit(c, g, seasons, ln, lam, 0.9, sd, base_name=cname)
                if r:
                    out += r
        print(f"  {c:12s} seasons={seasons[-4:]} ({time.time()-t0:.0f}s)", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(RES / "external_val.csv", index=False)
    piv = d.groupby("condition")[["auc", "rec_mfar", "far_mfar", "rec_fix", "far_fix",
                                  "high_bias_rel", "mae", "pte"]].mean()
    pd.set_option("display.width", 220)
    print(f"\n=== 국가 평균 ({d.country.nunique()}개국 복제) ===")
    print(piv.round(4).to_string())
    print(f"저장 → external_val.csv ({len(d)} rows, 국가 {d.country.nunique()}개)")
    return d


if __name__ == "__main__":
    sd = tuple(int(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else (0, 1, 2)
    main(sd)
