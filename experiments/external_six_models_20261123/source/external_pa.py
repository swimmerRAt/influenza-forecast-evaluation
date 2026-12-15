"""제안 모델의 다국가 외부 검증 — 국가를 표본 단위로 (사전등록 D12).

왜 필요한가
  한국 실험의 표본은 테스트 시즌 4개뿐이라 어떤 모델 간 차이도 유의해지지 않는다.
  같은 비교를 18개 독립 감시체계에서 반복하면 **표본이 국가 단위 n≈18**이 된다.

누수 차단 — leave-one-country-out 사전학습
  제안 모델은 다국가 코퍼스로 사전학습한다. 그 코퍼스가 바로 외부 검증 대상이므로,
  평가 국가를 **사전학습에서 제외**한다. 그 결과 이 실험은
  "다국가 사전학습이 처음 보는 감시체계로 전이되는가"에도 답한다.

비교 (같은 분할·같은 손실·같은 시드)
  peakaware_pre   제안 모델 + LOCO 사전학습
  peakaware       제안 모델, 사전학습 없음      ← 사전학습의 기여
  dlinear / lstm  기본 백본                      ← 구조의 기여
손실은 A_mse를 기본으로 하고, 제안 손실(proposed_L0.1)은 제안 모델에서만 추가 비교한다.

외부 코퍼스에는 기온 피처가 없다. 한국 실험과 절대 성능을 비교하지 않고 **모델 간 차이**만 본다.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from external_val import country_frames, build, windows, FEATS, L, H, TARGET_FAR, Cfg
from models import PeakAwarePatchTST, ModelConfig, patchify
from dl_baselines import DLinear, LSTMBaseline
import losses as LOSSES
from train import RES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, PATIENCE = 400, 40
PRE_EPOCHS, PRE_PATIENCE = 200, 25
CONDS = [("A_mse", "mse", 0.0), ("proposed_L0.1", "proposed", 0.1)]


def make_model(kind):
    if kind == "dlinear":
        return DLinear(seq_len=L, pred_len=H, c_in=len(FEATS)).to(DEVICE), False
    if kind == "lstm":
        return LSTMBaseline(seq_len=L, pred_len=H, c_in=len(FEATS)).to(DEVICE), False
    fi = {c: j for j, c in enumerate(FEATS)}
    mc = ModelConfig(in_features=len(FEATS), seq_len=L, patch_len=4, stride=1, pred_len=H,
                     delta_ili_idx=fi.get("delta_ili", 0), revin_target_idx=fi.get("ili", 0),
                     phase_feat_indices=[fi[c] for c in ("week_sin", "week_cos", "days_since_peak")
                                         if c in fi],
                     n_age_groups=0, use_revin=False,   # anchor 예측이므로 RevIN 미사용
                     # D25 새 제안 구성: 교차변수 어텐션 제거
                     use_cross_var_attn=(kind != "peakaware_nocross"))
    return PeakAwarePatchTST(mc).to(DEVICE), True


def fwd(model, X, patched):
    return model(patchify(X, 4, 1), None) if patched else model(X)


def fit_loop(model, patched, Xt, Yt, Xv, Yv, Hi, Lo, cfg, fn, epochs, patience, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best, bstate, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        fn(fwd(model, Xt, patched), Yt, cfg, Hi, Lo).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = float((fwd(model, Xv, patched) - Yv).abs().mean())
        if v < best - 1e-5:
            best, bstate, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if bstate:
        model.load_state_dict(bstate)
    return model


def _prep(w):
    o, Xw, Y = w
    anc = Xw[:, -1, 0][:, None]        # 원점에서 알려진 마지막 ILI (지연 시프트 반영됨)
    return o, Xw, Y, Y - anc, anc


def pretrain_pool(frames, exclude, te_start, seed):
    """평가 국가를 뺀 나머지 국가의 윈도우 (테스트 시작 이전으로 절단)."""
    Xs, Ys = [], []
    for c, (g, seasons) in frames.items():
        if c == exclude:
            continue
        g = g[g.date < te_start]
        if len(g) < L + H + 20:
            continue
        X, y, ok, season = build(g)
        med = np.nanmedian(X[ok], 0) if ok.any() else np.zeros(X.shape[1])
        X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0)[None, :])
        w = windows(X, y, ok, season, set(season[ok].tolist()))
        if w is None:
            continue
        _, Xw, Y, R, _ = _prep(w)
        sd = R.std() + 1e-8
        Xs.append((Xw - Xw.mean((0, 1))) / (Xw.std((0, 1)) + 1e-8))
        Ys.append(R / sd)                       # 국가별 표준화 → 규모 차이 제거
    if not Xs:
        return None
    rng = np.random.default_rng(seed)
    X = np.concatenate(Xs); Y = np.concatenate(Ys)
    p = rng.permutation(len(X))
    return X[p], Y[p]


AMP_FACTORS = (0.75, 1.5)          # D14와 동일한 배수
DUMP = [] if __import__("os").environ.get("EXT_DUMP_PREDS") else None


def run_country(country, g, seasons, frames, kind, cname, loss_name, lam, seed, pretrain,
                amp_aug=False):
    te_s, cal_s, va_s = seasons[-1], seasons[-2], seasons[-3]
    tr_s = set(seasons[:-3]) | {s for s in g.season.unique() if s not in seasons and s < va_s}
    if not tr_s:
        return []
    X, y, ok, season = build(g)
    tr_mask = ok & np.isin(season, list(tr_s))
    med = np.nanmedian(X[tr_mask], 0) if tr_mask.any() else np.nanmedian(X[ok], 0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0)[None, :])
    W = {k: windows(X, y, ok, season, p) for k, p in
         [("train", tr_s), ("val", {va_s}), ("cal", {cal_s}), ("test", {te_s})]}
    if any(W[k] is None for k in W):
        return []
    ytr = y[tr_mask]
    if len(ytr) < 30 or len(W["train"][0]) < 15:
        return []
    P = {k: _prep(w) for k, w in W.items()}
    hi_thr, lo_thr = np.quantile(ytr, 0.85), np.quantile(ytr, 0.5)
    high_thr, alarm_thr = np.quantile(ytr, 0.90), np.quantile(ytr, 0.75)
    mu, sd = P["train"][1].mean((0, 1)), P["train"][1].std((0, 1)) + 1e-8
    ymu, ysd = P["train"][3].mean(), P["train"][3].std() + 1e-8
    T = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32, device=DEVICE)
    TY = lambda A: torch.tensor((A - ymu) / ysd, dtype=torch.float32, device=DEVICE)

    torch.manual_seed(seed); np.random.seed(seed)
    model, patched = make_model(kind)
    cfg = Cfg(lam); fn = LOSSES.get(loss_name)

    if pretrain:
        te_start = pd.Timestamp(g.loc[np.isin(season, [te_s]) & ok, "date"].min())
        pool = pretrain_pool(frames, country, te_start, seed)
        if pool is not None:
            Xp, Yp = pool
            cut = int(len(Xp) * 0.85)
            Xpt = torch.tensor(Xp[:cut], dtype=torch.float32, device=DEVICE)
            Ypt = torch.tensor(Yp[:cut], dtype=torch.float32, device=DEVICE)
            Xpv = torch.tensor(Xp[cut:], dtype=torch.float32, device=DEVICE)
            Ypv = torch.tensor(Yp[cut:], dtype=torch.float32, device=DEVICE)
            zh = torch.zeros_like(Ypt, dtype=torch.bool)
            model = fit_loop(model, patched, Xpt, Ypt, Xpv, Ypv, zh, zh, cfg, fn,
                             PRE_EPOCHS, PRE_PATIENCE)

    # --- 진폭 증강 (사전등록 D17 실험 4): 학습 윈도우만 s배로 복제 ---
    # 한국에서 테스트를 보고 도입한 구성요소를, 그 결정에 관여하지 않은 외부 자료로 검증한다.
    Xtr_w, Ytr_w = P["train"][1], P["train"][3]
    Hi_raw, Lo_raw = P["train"][2] >= hi_thr, P["train"][2] < lo_thr
    if amp_aug:
        ic = [FEATS.index(c) for c in ("ili", "delta_ili", "ili_lag1", "ili_lag2", "ili_lag3")
              if c in FEATS]
        Xs, Ys, His, Los = [Xtr_w], [Ytr_w], [Hi_raw], [Lo_raw]
        for f_ in AMP_FACTORS:
            Xa = Xtr_w.copy(); Xa[..., ic] *= f_
            Xs.append(Xa); Ys.append(Ytr_w * f_); His.append(Hi_raw); Los.append(Lo_raw)
        Xtr_w = np.concatenate(Xs); Ytr_w = np.concatenate(Ys)
        Hi_raw = np.concatenate(His); Lo_raw = np.concatenate(Los)
    Xt, Yt = T(Xtr_w), TY(Ytr_w)
    Hi = torch.tensor(Hi_raw, device=DEVICE)
    Lo = torch.tensor(Lo_raw, device=DEVICE)
    model = fit_loop(model, patched, Xt, Yt, T(P["val"][1]), TY(P["val"][3]), Hi, Lo,
                     cfg, fn, EPOCHS, PATIENCE)
    model.eval()

    def predict(k):
        _, Xw, Y, _, anc = P[k]
        with torch.no_grad():
            p = fwd(model, T(Xw), patched).cpu().numpy() * ysd + ymu + anc
        return np.clip(p, 0, 2 * np.nanmax(ytr)), Y

    pc, Yc = predict("cal")
    lab_c = (Yc >= alarm_thr).ravel(); pc_f = pc.ravel()
    lo_m, hi_m = 0.2, 5.0
    for _ in range(40):                       # 보정 시즌에서 FAR=0.15가 되는 임계 배수
        mid = 0.5 * (lo_m + hi_m)
        far = ((pc_f >= alarm_thr * mid) & ~lab_c).sum() / max((~lab_c).sum(), 1)
        lo_m, hi_m = (mid, hi_m) if far > TARGET_FAR else (lo_m, mid)
    tm = 0.5 * (lo_m + hi_m)
    sd_c = float(np.std(ytr)) + 1e-8

    from sklearn.metrics import roc_auc_score
    pt, Yt_ = predict("test")
    if DUMP is not None:   # JAEHONG Major 7: 국가별 부트스트랩용 테스트 점 예측 저장
        for h in range(1, H + 1):
            DUMP.append(pd.DataFrame(dict(
                country=country, model=kind + ("_pre" if pretrain else "") + ("_amp" if amp_aug else ""),
                condition=cname, seed=seed, horizon=h, origin=np.arange(len(pt)), season=int(te_s),
                y_true=Yt_[:, h - 1], y_pred=pt[:, h - 1], alarm_thr=alarm_thr, thr_mult=tm, sd_c=sd_c,
                n_train_windows=len(W["train"][0]), n_train_weeks=int(tr_mask.sum()),
                train_start=str(pd.Timestamp(g.loc[tr_mask, "date"].min()).date()),
                train_end=str(pd.Timestamp(g.loc[tr_mask, "date"].max()).date()))))
    rows = []
    for h in range(1, H + 1):
        yt, yp = Yt_[:, h - 1], pt[:, h - 1]
        lab = yt >= alarm_thr; m = yt >= high_thr
        r = dict(country=country,
                 model=kind + ("_pre" if pretrain else "") + ("_amp" if amp_aug else ""),
                 condition=cname,
                 seed=seed, horizon=h, n=len(yt), season=int(te_s),
                 mae=float(np.mean(np.abs(yp - yt))),
                 mae_z=float(np.mean(np.abs(yp - yt)) / sd_c),
                 high_bias_z=float(np.mean(yp[m] - yt[m]) / sd_c) if m.any() else np.nan,
                 pte=float(abs(np.argmax(yp) - np.argmax(yt))), thr_mult=float(tm))
        if lab.std() > 0:
            r["auc"] = float(roc_auc_score(lab, yp))
            for tag, a in (("fix", yp >= alarm_thr), ("mfar", yp >= alarm_thr * tm)):
                tp = int((lab & a).sum()); fp = int((~lab & a).sum())
                fn_ = int((lab & ~a).sum()); tn = int((~lab & ~a).sum())
                r[f"rec_{tag}"] = tp / max(tp + fn_, 1)
                r[f"far_{tag}"] = fp / max(fp + tn, 1)
        rows.append(r)
    return rows


SPECS = [("peakaware", True, "A_mse"), ("peakaware", False, "A_mse"),
         ("peakaware", True, "proposed_L0.1"),
         ("dlinear", False, "A_mse"), ("lstm", False, "A_mse")]


def main(seeds=(0, 1, 2), specs=SPECS, tag=""):
    frames = country_frames()
    print(f"대상 국가 {len(frames)}개", flush=True)
    cmap = {c: (ln, lam) for c, ln, lam in CONDS}
    out, t0 = [], time.time()
    p = RES / f"external_pa{tag}.csv"
    for c, (g, seasons) in frames.items():
        for spec in specs:
            kind, pre, cname = spec[0], spec[1], spec[2]
            amp = spec[3] if len(spec) > 3 else False
            ln, lam = cmap[cname]
            for sd in seeds:
                try:
                    out += run_country(c, g, seasons, frames, kind, cname, ln, lam, sd, pre,
                                       amp_aug=amp)
                except Exception as e:
                    print(f"  !! {c} {kind} pre={pre} amp={amp} {cname} s{sd}: "
                          f"{type(e).__name__}: {e}",
                          flush=True)
        pd.DataFrame(out).to_csv(p, index=False)
        print(f"  {c:12s} ({time.time()-t0:.0f}s, 누적 {len(out)})", flush=True)
    d = pd.DataFrame(out)
    if DUMP:
        pd.concat(DUMP, ignore_index=True).to_csv(RES / f"external_preds{tag}.csv", index=False)
    print(d.groupby(["model", "condition"])[["mae_z", "rec_mfar", "auc", "high_bias_z"]]
          .mean().round(4).to_string())
    print(f"저장 → {p.name} ({len(d)} rows, 국가 {d.country.nunique()}개)")
    return d


if __name__ == "__main__":
    sd = tuple(int(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else (0, 1, 2)
    main(sd, tag=sys.argv[2] if len(sys.argv) > 2 else "")


# ------------------------------------------------------------ 국가 단위 검정
def stats(tag="", ours=("peakaware_pre", "A_mse")):
    """국가를 표본 단위로 한 대응검정 (사전등록 D12).

    한국 실험은 시즌 4개가 표본이라 검정력이 없었다. 여기서는 국가가 독립 단위이므로
    n≈18이 되고, 이것이 제안 모델 비교에서 유일하게 검정력 있는 근거다.
    """
    from scipy import stats as st
    from stats_infer import holm
    d = pd.read_csv(RES / f"external_pa{tag}.csv")
    mets = ["mae_z", "rec_mfar", "auc", "high_bias_z", "pte"]
    lower = {"mae_z": True, "rec_mfar": False, "auc": False, "pte": True}
    u = (d.groupby(["model", "condition", "country"])[mets].mean().reset_index())
    u["abs_high_bias_z"] = u.high_bias_z.abs()
    mets = mets + ["abs_high_bias_z"]; lower["abs_high_bias_z"] = True
    o = u[(u.model == ours[0]) & (u.condition == ours[1])].set_index("country")
    rows = []
    for (m, c), g in u.groupby(["model", "condition"]):
        if (m, c) == tuple(ours):
            continue
        x = g.set_index("country")
        idx = o.index.intersection(x.index)
        for met in mets:
            diff = (o.loc[idx, met] - x.loc[idx, met]).dropna()
            n = len(diff)
            if n < 3 or diff.std(ddof=1) == 0:
                continue
            t, p = st.ttest_1samp(diff, 0.0)
            hw = st.sem(diff) * st.t.ppf(0.975, n - 1)
            rng = np.random.default_rng(0)
            draws = np.array([rng.choice(diff.values, n, replace=True).mean() for _ in range(10000)])
            better = (diff < 0) if lower.get(met, True) else (diff > 0)
            rows.append(dict(comparator=f"{m} / {c}", metric=met, n_country=n,
                             ours=float(o.loc[idx, met].mean()), other=float(x.loc[idx, met].mean()),
                             delta=float(diff.mean()), lo=float(diff.mean() - hw),
                             hi=float(diff.mean() + hw), p=float(p),
                             boot_lo=float(np.percentile(draws, 2.5)),
                             boot_hi=float(np.percentile(draws, 97.5)),
                             countries_ours_better=f"{int(better.sum())}/{n}"))
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for met, g in R.groupby("metric"):
        R.loc[g.index, "p_holm"] = holm(g["p"].fillna(1.0).values)
    R.to_csv(RES / f"external_pa_tests{tag}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("=== 국가 평균 ===")
    print(u.groupby(["model", "condition"])[mets].mean().round(4).to_string())
    print(f"\n=== {ours[0]} / {ours[1]} − 비교 모델 (국가 단위 대응검정) ===")
    print(R[R.metric == "mae_z"][["comparator", "ours", "other", "delta", "lo", "hi",
                                  "p", "p_holm", "countries_ours_better"]]
          .round(4).to_string(index=False))
    return R
