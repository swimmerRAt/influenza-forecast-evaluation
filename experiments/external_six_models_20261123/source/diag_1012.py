"""1012 진단: PP-Former(pp_full)가 어디서 GBM 계열에 지는가 (테스트 시즌 탐색 — 개선안은 전향 검증 전용)."""
import numpy as np, pandas as pd, eval_1006 as V, rank_p1b as R
from train import RES
pd.set_option('display.width', 220)
d, ctx, keep, s1 = V.build_common()
te = d[d.split == "test"].copy()
PP, GA, GT, RA, CG = "pp_strict_S1 / strict", "lightgbm_anchor / baseline", "lightgbm_anchor_tuned@strict / baseline", "ridge_anchor_tuned@strict / baseline", "colagnn / valsel@ens3"
te["z"] = R._aez(te, ctx)
K = ["fold", "age_group", "horizon", "date"]
w = te[te.model_id.isin([PP, GA, GT, RA, CG])].pivot_table(index=K, columns="model_id", values="z")
yt = te[te.model_id == PP].set_index(K).y_true
yp = te.pivot_table(index=K, columns="model_id", values="y_pred")
w["y"] = yt
sd = np.array([ctx[(f, a)]["sd"] for f, a, h, dd in w.index]); hi = np.array([ctx[(f, a)]["high"] for f, a, h, dd in w.index]); al = np.array([ctx[(f, a)]["alarm"] for f, a, h, dd in w.index])
# 국면: 해당 셀에서 타깃 주의 ILI 변화 방향(실측 기준, 사후 라벨)
w = w.sort_index()
w["dy"] = w.groupby(level=["fold", "age_group", "horizon"]).y.diff()
w["phase"] = np.select([w.y >= hi, w.y < al, w.dy > 0], ["high(≥q90)", "low(<q75)", "rising"], "falling")
w["D_GA"] = w[PP] - w[GA]; w["D_RA"] = w[PP] - w[RA]
def tab(by):
    g = w.groupby(by)
    return pd.DataFrame({"n": g.size(), "PP": g[PP].mean(), "GBM-anch": g[GA].mean(), "Ridge-AT": g[RA].mean(), "PP-GBManch": g.D_GA.mean(), "share_of_gap": g.D_GA.sum() / w.D_GA.sum()}).round(3)
print("== 연령군"); print(tab(w.index.get_level_values("age_group")).to_string())
print("== 호라이즌"); print(tab(w.index.get_level_values("horizon")).to_string())
print("== 시즌"); print(tab(w.index.get_level_values("fold")).to_string())
print("== 국면"); print(tab(w.phase).to_string())
# 부호 있는 오차(편향): 정점 구간 과소추정?
bias = (yp[[PP, GA, RA]].sub(yt, axis=0)).div(sd, axis=0)
bias["phase"] = w.phase.reindex(bias.index)
print("== 국면별 부호 오차(표준화, 음수=과소)"); print(bias.groupby("phase").mean().round(3).to_string())
# 오차 상관 (앙상블 보완성)
print("== 셀 오차 상관(PP vs)", {m: round(np.corrcoef(w[PP], w[m])[0, 1], 3) for m in [GA, RA, CG]})
for a in (0.3, 0.5, 0.7):
    e = (a * yp[PP] + (1 - a) * yp[GA] - yt).abs() / sd
    print(f"   고정가중 {a:.1f}·PP+{1-a:.1f}·GBManch 진단 sMAE(점평균) {e.mean():.3f}  vs PP {w[PP].mean():.3f}, GBM-anch {w[GA].mean():.3f}")
