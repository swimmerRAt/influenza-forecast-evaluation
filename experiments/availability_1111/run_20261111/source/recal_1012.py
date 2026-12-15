"""PP-Former 보정 단계 (보정 시즌에서 폴드×호라이즌 배율 k ∈ [0.80,1.40] 격자, sMAE 최소) → 테스트 1회 적용.
비교군은 원래대로. 결과: 23개 비교 + 경보·AUC."""
import json, numpy as np, pandas as pd, eval_1006 as V, model_compare as MC
from statsmodels.stats.multitest import multipletests
from train import RES
pd.set_option("display.width", 220)
G = np.round(np.arange(0.80, 1.41, 0.02), 2)
d, ctx, keep, s1 = V.build_common()
A1 = "peakaware_cj_A1 / valsel@ens5"
x = d[d.model_id == A1].copy(); x["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(x.fold, x.age_group)]
def smae(g, k):
    e = np.abs(k * g.y_pred - g.y_true) / g.sd
    return e.groupby([g.age_group]).mean().mean()
cal = x[x.split == "cal"]
kfh = {f"{f}|{h}": float(G[np.argmin([smae(cal[(cal.fold == f) & (cal.horizon == h)], k) for k in G])])
       for f in sorted(cal.fold.unique()) for h in (1, 2, 3, 4)}
y = d[d.model_id == A1].copy()
y["y_pred"] = y.y_pred * [kfh[f"{f}|{h}"] for f, h in zip(y.fold, y.horizon)]
y["model_id"] = "pp_recal / A1"; y["family"] = "pp_recal"; y["condition"] = "A1"
d2 = pd.concat([d, y], ignore_index=True)
M = MC.season_metrics(d2, ctx); M.to_csv(RES / "recal_1012_season_metrics.csv", index=False)
T = M.groupby("model_id")[["mae_z", "mae", "rec_mfar", "auc_cell"]].mean()
show = ["pp_recal / A1", A1, "pp_strict_S1 / strict", "lightgbm_anchor / baseline", "lightgbm_anchor_tuned@strict / baseline",
        "lightgbm_tuned@strict / baseline", "ridge_anchor_tuned@strict / baseline", "colagnn / valsel@ens3", "persistence / baseline"]
print(T.loc[show].round(3).sort_values("mae_z").to_string())
c = pd.read_csv(RES / "strict_compare_FULL.csv").comparator.tolist()
Rr = MC.compare(M[M.model_id.isin(c + ["pp_recal / A1"])], "pp_recal / A1"); Rr = Rr[Rr.metric == "mae_z"].copy()
Rr["p_holm"] = multipletests(Rr.p.fillna(1), method="holm")[1]; Rr.to_csv(RES / "recal_1012_compare.csv", index=False)
print("\nfavorable", int((Rr.delta < 0).sum()), "of", len(Rr), "| all-season wins", int((Rr.seasons_ours_better == "4/4").sum()))
print(Rr.sort_values("delta")[["comparator", "delta", "lo", "hi", "p", "p_holm", "seasons_ours_better"]].round(3).to_string(index=False))
H = M.copy()
(RES / "recal_1012_k.json").write_text(json.dumps(kfh, indent=1)); print(kfh)
