"""최종안 점예측(E4 분위수75 + 폴드×호라이즌 보정)의 23개 비교군 대비 표 + 호라이즌·연령·시즌·정점 지표."""
import json, numpy as np, pandas as pd, eval_1006 as V, model_compare as MC, rank_p1b as R
from statsmodels.stats.multitest import multipletests
from train import RES
pd.set_option("display.width", 230)
G = np.round(np.arange(0.80, 1.41, 0.02), 2)
d, ctx, keep, s1 = V.build_common()
dl = R._load_dl("P1b_realtime")
ARMS = [f"peakaware_cj_A{i}" for i in (1, 2, 3, 4)]
x = dl[dl.family.isin(ARMS) & (dl.condition == "C_pinball75") & dl.split.isin(["val", "cal", "test"])]
e = R._ensemble(x)
for c in ("family", "condition", "fold", "age_group", "split"): e[c] = e[c].astype(str)
K = ["fold", "age_group", "horizon", "date", "split", "target_idx"] if "target_idx" in e else ["fold", "age_group", "horizon", "date", "split"]
f = e.groupby(K, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
f["sd"] = [ctx[(a, b)]["sd"] for a, b in zip(f.fold, f.age_group)]
cal = f[f.split == "cal"]
sm = lambda g, k: (np.abs(k * g.y_pred - g.y_true) / g.sd).groupby(g.age_group).mean().mean()
kfh = {f"{a}|{h}": float(G[np.argmin([sm(cal[(cal.fold == a) & (cal.horizon == h)], k) for k in G])]) for a in cal.fold.unique() for h in (1, 2, 3, 4)}
f["y_pred"] = f.y_pred * [kfh[f"{a}|{h}"] for a, h in zip(f.fold, f.horizon)]
f = f.drop(columns="sd").assign(model_id="PP-Former final / point", family="PP-Former final", condition="point", seed=0)
f["date"] = pd.to_datetime(f.date); d["date"] = pd.to_datetime(d.date)
te = f[f.split == "test"]; te = te[pd.MultiIndex.from_frame(te[["fold", "age_group", "horizon", "date"]]).isin(keep)]
f = pd.concat([f[f.split != "test"], te])
d2 = pd.concat([d, f], ignore_index=True)
M = MC.season_metrics(d2, ctx); M.to_csv(RES / "final_1012_season_metrics.csv", index=False)
T = M.groupby("model_id")[["mae_z", "mae", "auc_cell", "pte", "high_bias_z"]].mean()
print("points", len(te)); print(T.loc[["PP-Former final / point", "lightgbm_anchor / baseline", "lightgbm_anchor_tuned@strict / baseline", "ridge_anchor_tuned@strict / baseline", "pp_strict_S1 / strict"]].round(3).to_string())
print(M[M.model_id == "PP-Former final / point"].set_index("fold").mae_z.round(3).to_dict())
c = pd.read_csv(RES / "strict_compare_FULL.csv").comparator.tolist()
Rr = MC.compare(M[M.model_id.isin(c + ["PP-Former final / point"])], "PP-Former final / point"); Rr = Rr[Rr.metric == "mae_z"].copy()
Rr["p_holm"] = multipletests(Rr.p.fillna(1), method="holm")[1]; Rr.to_csv(RES / "final_1012_compare.csv", index=False)
print(Rr.sort_values("delta")[["comparator", "delta", "lo", "hi", "p", "p_holm", "seasons_ours_better"]].round(3).to_string(index=False))
H, A, cells = V.strata_perfold(d2, ctx)
print(H.loc[["PP-Former final / point", "lightgbm_anchor / baseline", "ridge_anchor_tuned@strict / baseline"]].round(3).to_string())
print(A.idxmin().to_dict())
(RES / "final_1012_k.json").write_text(json.dumps(kfh, indent=1))
