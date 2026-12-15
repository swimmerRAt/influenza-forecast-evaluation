"""출력 배율 분석: (1) 보정 시즌에서 고른 배율을 테스트에 1회 적용(정당), (2) 테스트 배율 곡선(참고, 선택 금지).
모든 모델에 같은 절차. 예측 ŷ → k·ŷ (k 격자), 폴드별·호라이즌별 두 가지."""
import numpy as np, pandas as pd, rank_p1b as R, eval_ext as E
from train import RES
pd.set_option("display.width", 220)
ctx = E._fold_ctx(); K = ["fold", "age_group", "horizon", "date"]
dl = R._load_dl("P1b_realtime")
pp = R._ensemble(dl[(dl.family == "peakaware_cj_A1") & (dl.condition == "A_mse") & dl.split.isin(["cal", "test"])]).assign(m="PP-Former (A1)")
b = pd.read_csv(RES / "preds_baselines_P1b_realtime.csv", dtype={"age_group": str}, parse_dates=["date"])
s = pd.read_csv(RES / "preds_baselines_P1b_realtime_strict.csv", dtype={"age_group": str}, parse_dates=["date"])
col = lambda x: x["family"] if "family" in x else x["model"]
parts = [pp[K + ["split", "y_true", "y_pred", "m"]]]
for src, name, lab in [(b, "lightgbm_anchor", "GBM, anchored"), (s, "lightgbm_anchor_tuned@strict", "GBM-AT"), (s, "ridge_anchor_tuned@strict", "Ridge-AT")]:
    x = src[col(src) == name]; x = x[x.split.isin(["cal", "test"])]
    parts.append(x[K + ["split", "y_true", "y_pred"]].assign(m=lab))
d = pd.concat(parts, ignore_index=True); d["date"] = pd.to_datetime(d.date)
te = d[d.split == "test"]; cnt = te.groupby(K).m.nunique(); keep = cnt[cnt == d.m.nunique()].index
d = pd.concat([d[d.split == "cal"], te.set_index(K).loc[keep].reset_index()], ignore_index=True)
d["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(d.fold, d.age_group)]
G = np.round(np.arange(0.80, 1.41, 0.02), 2)

def smae(x, k):   # 셀(폴드×연령×호라이즌) 평균 → 폴드 평균
    e = (np.abs(k * x.y_pred - x.y_true) / x.sd)
    return e.groupby([x.fold, x.age_group, x.horizon]).mean().groupby(level=0).mean().mean()

rows, curve = [], {}
for m, x in d.groupby("m"):
    cal, tst = x[x.split == "cal"], x[x.split == "test"]
    # (1a) 폴드별 단일 배율: 보정 시즌 sMAE 최소
    kf = {f: G[np.argmin([smae(cal[cal.fold == f], k) for k in G])] for f in sorted(cal.fold.unique())}
    t1 = tst.copy(); t1["y_pred"] = t1.y_pred * t1.fold.map(kf)
    # (1b) 폴드×호라이즌별 배율
    kfh = {(f, h): G[np.argmin([smae(cal[(cal.fold == f) & (cal.horizon == h)], k) for k in G])] for f in kf for h in (1, 2, 3, 4)}
    t2 = tst.copy(); t2["y_pred"] = t2.y_pred * [kfh[(f, h)] for f, h in zip(t2.fold, t2.horizon)]
    rows.append(dict(model=m, raw=smae(tst, 1.0), cal_fold_k=smae(t1, 1.0), cal_fold_h_k=smae(t2, 1.0), k_by_fold=kf))
    curve[m] = [smae(tst, k) for k in G]
T = pd.DataFrame(rows).set_index("model"); print("== (1) 보정 시즌에서 고른 배율을 테스트에 적용 (정당)"); print(T.round(4).to_string())
C = pd.DataFrame(curve, index=G); print("\n== (2) 참고: 테스트 배율 곡선 (선택 금지)"); print(C.round(4).iloc[::2].to_string())
print("\n테스트 최적(참고):", {m: (float(C[m].idxmin()), round(C[m].min(), 4)) for m in C})
T.to_csv(RES / "scale_1012_cal.csv"); C.to_csv(RES / "scale_1012_testcurve.csv")
