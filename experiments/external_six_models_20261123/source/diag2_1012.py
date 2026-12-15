"""1012 진단 2: 문맥 길이·dropout·구조 후보 8계열을 같은 점(8계열+기준선 공통)에서 비교, 후보 평균 앙상블 진단."""
import numpy as np, pandas as pd, rank_p1b as R, eval_ext as E
pd.set_option('display.width', 220)
ctx = E._fold_ctx()
out, pick, _ = R.build("P1b_realtime")
te = out[out.split == "test"].copy()
F = [f"peakaware_{v} / valsel@ens5" if v in ("d3_nocross","d3_nomulti","d2_nomulti_L26") else f"peakaware_{v} / valsel@ens3"
     for v in ("d3_nocross","d3_nomulti","d2_nocross","d2_nomulti","d3_nocross_L26","d3_nomulti_L26","d2_nocross_L26","d2_nomulti_L26")]
F = [f for f in F if f in set(te.model_id)] 
B = ["lightgbm_anchor / baseline", "ridge_anchor_tuned / baseline", "chronos_bolt / zeroshot", "chronos_bolt / zeroshot_L16"]
B = [b for b in B if b in set(te.model_id)]
K = ["fold", "age_group", "horizon", "date"]
x = te[te.model_id.isin(F + B)]
cnt = x.groupby(K).model_id.nunique(); keep = cnt[cnt == len(F + B)].index
x = x.set_index(K).loc[keep].reset_index(); x["z"] = R._aez(x, ctx)
s = x.groupby(["model_id", "fold"]).z.mean().unstack(); s["mean"] = s.mean(1)
print("공유점", len(keep)); print(s.sort_values("mean").round(3).to_string())
p = x[x.model_id.isin(F)].pivot_table(index=K, columns="model_id", values="y_pred")
yt = x[x.model_id == F[0]].set_index(K).y_true.reindex(p.index)
sd = np.array([ctx[(f, a)]["sd"] for f, a, h, d in p.index])
for nm, cols in [("8계열 평균", F), ("L16 4계열 평균", F[:4]), ("L26 4계열 평균", F[4:])]:
    e = pd.Series((p[cols].mean(1) - yt).abs().values / sd, index=p.index)
    print(nm, e.groupby(level="fold").mean().round(3).to_dict(), round(e.groupby(level="fold").mean().mean(), 3))
