"""보정 고정 상태에서 정확도·경보 재현율 개선 후보 진단 (기존 예측만). 튜닝(val)·테스트 모두 보고, 선택은 튜닝으로."""
import numpy as np, pandas as pd, eval_1006 as V, model_compare as MC, eval_ext as E
from train import RES
pd.set_option("display.width", 230)
G = np.round(np.arange(0.80, 1.41, 0.02), 2)
d, ctx, keep, s1 = V.build_common()
ARMS = [f"peakaware_cj_A{i} / valsel@ens5" for i in (1, 2, 3, 4)]
K = ["fold", "age_group", "horizon", "date", "split"]

def recal(x, name):
    x = x.copy(); x["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(x.fold, x.age_group)]
    cal = x[x.split == "cal"]
    sm = lambda g, k: (np.abs(k * g.y_pred - g.y_true) / g.sd).groupby(g.age_group).mean().mean()
    kfh = {(f, h): G[np.argmin([sm(cal[(cal.fold == f) & (cal.horizon == h)], k) for k in G])] for f in cal.fold.unique() for h in (1, 2, 3, 4)}
    x["y_pred"] = x.y_pred * [kfh[(f, h)] for f, h in zip(x.fold, x.horizon)]
    x["model_id"] = name; x["family"] = name; x["condition"] = "c"
    return x.drop(columns="sd")

a1 = d[d.model_id == ARMS[0]]
e4 = d[d.model_id.isin(ARMS)].groupby(K, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
e4 = e4.assign(model_id="E4 / raw", family="E4", condition="raw", seed=0)
new = [recal(a1, "A1+recal"), e4, recal(e4, "E4+recal")]
d2 = pd.concat([d] + new, ignore_index=True)
ids = ["A1+recal", ARMS[0], "E4 / raw", "E4+recal", "lightgbm_anchor / baseline", "lightgbm_anchor_tuned@strict / baseline", "ridge_anchor_tuned@strict / baseline"]
M = MC.season_metrics(d2[d2.model_id.isin(ids)], ctx)
T = M.groupby("model_id")[["mae_z", "rec_mfar", "far_mfar", "auc_cell"]].mean()
# 경보 배수 폴드별 재적합 (D8 방식)
P = V.alarm_perfold_multiplier(d2, ctx, ids).set_index("model")
T = T.join(P[["rec_perfold_mult", "far_perfold_mult"]])
# 튜닝 시즌 sMAE (val split 이 있는 경우)
v = d2[(d2.split == "val") & d2.model_id.isin(ids)].copy()
if len(v):
    v["z"] = np.abs(v.y_pred - v.y_true) / [ctx[(f, a)]["sd"] for f, a in zip(v.fold, v.age_group)]
    T["val_sMAE"] = v.groupby(["model_id", "fold", "age_group", "horizon"]).z.mean().groupby(["model_id", "fold"]).mean().groupby("model_id").mean()
print(T.round(3).sort_values("mae_z").to_string())
print("splits available:", sorted(d.split.unique()))
