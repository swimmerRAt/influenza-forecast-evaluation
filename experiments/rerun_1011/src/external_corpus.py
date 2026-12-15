"""외부 18개국판 — 설계 A(연령별 계열 코퍼스) 판정과 최종 구성 확증 (docs/protocol_1010_corpus_seeds.md §1·§4).

external_pa.run_country 의 학습 절차를 그대로 쓰고 두 가지만 바꾼다.
  1. LOCO 사전학습 풀: design='age' 이면 풀 국가(평가 국가 제외)의 연령별 계열을 더한다.
     design='base' 의 풀은 external_pa.pretrain_pool 과 비트 단위로 같다(check_pool 로 확인).
  2. 튜닝(val) · 보정(cal) · 테스트 시즌의 **점별 예측**을 저장한다(앙상블 지표는 eval 단계에서 계산).
구조: peakaware_nocross(external_pa 와 같음), peakaware_nomulti(교차변수 어텐션 유지, 다중스케일 제거).
드롭아웃 등 나머지 설정은 external_pa 그대로(ModelConfig 기본값).

출력 results/external_corpus_{tag}.csv (점별 예측), results/external_corpus_{tag}_ctx.csv (국가별 상수)
사용: python3 external_corpus.py <design> <kinds,csv> <conds,csv> <seeds,csv> <tag>
"""
import os, sys, time
os.environ["EXT_DR_LAG"] = "1"            # P1b 주 프로토콜(검출률 1주 지연) — external_val import 전에 고정
from pathlib import Path
import numpy as np, pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import external_pa as XP
from external_val import country_frames, build, windows, FEATS, L, H, Cfg
from models import PeakAwarePatchTST, ModelConfig
import losses as LOSSES
from train import RES, BASE

DEVICE = XP.DEVICE
# 한국 손실 후보 5종을 외부 학습 손실로 옮긴 것 (loss_zoo.conditions 와 같은 이름 · 값)
CONDS = {"A_mse": ("mse", 0.0, 0.9), "asym_mae_L2": ("asym_mae", 2.0, 0.9),
         "C_pinball75": ("pinball", 0.0, 0.75), "weight_hi_L0.4": ("weight_hi", 0.4, 0.9),
         "asym_mae_L0.4": ("asym_mae", 0.4, 0.9)}


def age_frames():
    """pretrain_multi_age.csv 의 연령별 계열 → country_frames 와 같은 열(iy, iw, season, ok)."""
    d = pd.read_csv(BASE / "data" / "panel" / "pretrain_multi_age.csv", parse_dates=["date"])
    d = d[d.country.str.contains("|", regex=False)].copy()
    iso = d.date.dt.isocalendar()
    d["iy"] = iso.year.astype(int); d["iw"] = iso.week.astype(int)
    d["season"] = np.where(d.iw >= 36, d.iy, d.iy - 1)
    cov = (((d.iy > 2020) | ((d.iy == 2020) & (d.iw >= 14)))
           & ((d.iy < 2022) | ((d.iy == 2022) & (d.iw <= 22))))
    d["ok"] = d.ili.notna() & ~cov
    return {c: g.sort_values("date").reset_index(drop=True) for c, g in d.groupby("country")}


def pool(items, exclude, te_start, seed):
    """external_pa.pretrain_pool 과 같은 계산. items = [(이름, g)] 순서대로."""
    Xs, Ys = [], []
    for c, g in items:
        if c.split("|")[0] == exclude:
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
        _, Xw, Y, R, _ = XP._prep(w)
        sd = R.std() + 1e-8
        Xs.append((Xw - Xw.mean((0, 1))) / (Xw.std((0, 1)) + 1e-8))
        Ys.append(R / sd)
    if not Xs:
        return None
    rng = np.random.default_rng(seed)
    X = np.concatenate(Xs); Y = np.concatenate(Ys)
    p = rng.permutation(len(X))
    return X[p], Y[p]


def pool_items(frames, ages, design):
    items = [(c, g) for c, (g, _) in frames.items()]
    if design == "age":
        items += [(k, g) for k, g in ages.items() if k.split("|")[0] in frames]
    return items


def make_model(kind):
    if kind == "peakaware_nocross":
        return XP.make_model(kind)
    assert kind == "peakaware_nomulti", kind
    fi = {c: j for j, c in enumerate(FEATS)}
    mc = ModelConfig(in_features=len(FEATS), seq_len=L, patch_len=4, stride=1, pred_len=H,
                     delta_ili_idx=fi.get("delta_ili", 0), revin_target_idx=fi.get("ili", 0),
                     phase_feat_indices=[fi[c] for c in ("week_sin", "week_cos", "days_since_peak") if c in fi],
                     n_age_groups=0, use_revin=False, use_cross_var_attn=True, use_multiscale_cnn=False)
    return PeakAwarePatchTST(mc).to(DEVICE), True


def run_country(country, g, seasons, items, kind, cond, seed):
    """external_pa.run_country 와 같은 학습. 반환: 점별 예측 rows, 국가 상수."""
    ln, lam, q = CONDS[cond]
    te_s, cal_s, va_s = seasons[-1], seasons[-2], seasons[-3]
    tr_s = set(seasons[:-3]) | {s for s in g.season.unique() if s not in seasons and s < va_s}
    if not tr_s:
        return [], None
    X, y, ok, season = build(g)
    tr_mask = ok & np.isin(season, list(tr_s))
    med = np.nanmedian(X[tr_mask], 0) if tr_mask.any() else np.nanmedian(X[ok], 0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0)[None, :])
    W = {k: windows(X, y, ok, season, p) for k, p in
         [("train", tr_s), ("val", {va_s}), ("cal", {cal_s}), ("test", {te_s})]}
    if any(W[k] is None for k in W):
        return [], None
    ytr = y[tr_mask]
    if len(ytr) < 30 or len(W["train"][0]) < 15:
        return [], None
    P = {k: XP._prep(w) for k, w in W.items()}
    hi_thr, lo_thr = np.quantile(ytr, 0.85), np.quantile(ytr, 0.5)
    high_thr, alarm_thr = np.quantile(ytr, 0.90), np.quantile(ytr, 0.75)
    mu, sd = P["train"][1].mean((0, 1)), P["train"][1].std((0, 1)) + 1e-8
    ymu, ysd = P["train"][3].mean(), P["train"][3].std() + 1e-8
    T = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32, device=DEVICE)
    TY = lambda A: torch.tensor((A - ymu) / ysd, dtype=torch.float32, device=DEVICE)

    torch.manual_seed(seed); np.random.seed(seed)
    model, patched = make_model(kind)
    cfg = Cfg(lam, q); fn = LOSSES.get(ln)

    te_start = pd.Timestamp(g.loc[np.isin(season, [te_s]) & ok, "date"].min())
    pl = pool(items, country, te_start, seed)
    if pl is not None:
        Xp, Yp = pl
        cut = int(len(Xp) * 0.85)
        Xpt = torch.tensor(Xp[:cut], dtype=torch.float32, device=DEVICE)
        Ypt = torch.tensor(Yp[:cut], dtype=torch.float32, device=DEVICE)
        Xpv = torch.tensor(Xp[cut:], dtype=torch.float32, device=DEVICE)
        Ypv = torch.tensor(Yp[cut:], dtype=torch.float32, device=DEVICE)
        zh = torch.zeros_like(Ypt, dtype=torch.bool)
        model = XP.fit_loop(model, patched, Xpt, Ypt, Xpv, Ypv, zh, zh, cfg, fn,
                            XP.PRE_EPOCHS, XP.PRE_PATIENCE)
    Xtr_w, Ytr_w = P["train"][1], P["train"][3]
    Hi = torch.tensor(P["train"][2] >= hi_thr, device=DEVICE)
    Lo = torch.tensor(P["train"][2] < lo_thr, device=DEVICE)
    model = XP.fit_loop(model, patched, T(Xtr_w), TY(Ytr_w), T(P["val"][1]), TY(P["val"][3]), Hi, Lo,
                        cfg, fn, XP.EPOCHS, XP.PATIENCE)
    model.eval()
    rows = []
    for k in ("val", "cal", "test"):
        o, Xw, Y, _, anc = P[k]
        with torch.no_grad():
            p = XP.fwd(model, T(Xw), patched).cpu().numpy() * ysd + ymu + anc
        p = np.clip(p, 0, 2 * np.nanmax(ytr))
        for hh in range(H):
            rows += [(country, kind, cond, seed, k, hh + 1, int(oo), float(yt), float(yp))
                     for oo, yt, yp in zip(o, Y[:, hh], p[:, hh])]
    ctx = dict(country=country, sd_c=float(np.std(ytr)) + 1e-8, alarm_thr=float(alarm_thr),
               high_thr=float(high_thr), te_season=int(te_s), va_season=int(va_s), cal_season=int(cal_s),
               n_pool=0 if pl is None else len(pl[0]))
    return rows, ctx


COLS = ["country", "kind", "condition", "seed", "split", "horizon", "origin", "y_true", "y_pred"]


def main(design, kinds, conds, seeds, tag):
    frames = country_frames()
    ages = age_frames() if design == "age" else {}
    items = pool_items(frames, ages, design)
    out_p = RES / f"external_corpus_{tag}.csv"
    ctx_p = RES / f"external_corpus_{tag}_ctx.csv"
    have = pd.read_csv(out_p) if out_p.exists() else pd.DataFrame(columns=COLS)
    done = set(map(tuple, have[["country", "kind", "condition", "seed"]].drop_duplicates().values)) if len(have) else set()
    ctxs = pd.read_csv(ctx_p).to_dict("records") if ctx_p.exists() else []
    parts, t0 = [have] if len(have) else [], time.time()
    print(f"design={design} 국가 {len(frames)}개, 풀 계열 {len(items)}개, kinds={kinds} conds={conds} seeds={seeds}", flush=True)
    for c, (g, seasons) in frames.items():
        new = []
        for kind in kinds:
            for cond in conds:
                for s in seeds:
                    if (c, kind, cond, s) in done:
                        continue
                    try:
                        r, cx = run_country(c, g, seasons, items, kind, cond, s)
                    except Exception as e:
                        print(f"  !! {c} {kind} {cond} s{s}: {type(e).__name__}: {e}", flush=True)
                        continue
                    new += r
                    if cx is not None and not any(x["country"] == c for x in ctxs):
                        ctxs.append(cx)
        if new:
            parts.append(pd.DataFrame(new, columns=COLS))
            pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
            pd.DataFrame(ctxs).to_csv(ctx_p, index=False)
        print(f"  {c:12s} ({time.time() - t0:.0f}s)", flush=True)
    print(f"저장 → {out_p.name}", flush=True)


def check_pool(country="Belgium", seed=0):
    """design='base' 풀이 external_pa.pretrain_pool 과 같은지 확인."""
    frames = country_frames()
    g, seasons = frames[country]
    _, _, ok, season = build(g)
    te_start = pd.Timestamp(g.loc[np.isin(season, [seasons[-1]]) & ok, "date"].min())
    a = XP.pretrain_pool(frames, country, te_start, seed)
    b = pool(pool_items(frames, {}, "base"), country, te_start, seed)
    c = pool(pool_items(frames, age_frames(), "age"), country, te_start, seed)
    print("base 풀 동일:", np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]),
          "| 창 수 base", len(b[0]), "age", len(c[0]))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check_pool()
    else:
        main(sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","),
             tuple(int(s) for s in sys.argv[4].split(",")), sys.argv[5])
