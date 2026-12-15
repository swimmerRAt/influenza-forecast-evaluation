"""원고 0926판 수치 일괄 산출 — 새 제안 구성, 공정 공통점(D27).
표 3(상위 모델), 표 4(쌍대 검정: 네 시즌 모델은 공통점, ETS는 자기 시즌), 호라이즌·연령군(시즌 평균)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, model_compare as MC, naming as N
from train import RES

OURS = R.OURS
CELL = ["fold", "age_group", "horizon", "date"]
out, pick, ctx = R.build("P1b_realtime")
te = out[out.split == "test"]
full_ids = R._full_season_models(te)
keep = R._common_keep(te[te.model_id.isin(full_ids)])
mask = pd.MultiIndex.from_frame(out[CELL]).isin(keep)
d_c = out[(out.split != "test") | mask].copy(); d_c["seed"] = 0
d_a = out.copy(); d_a["seed"] = 0

M = MC.season_metrics(d_c, ctx)
M = M[M.model_id.isin(full_ids)]
comp = lambda s: s.model_id.isin(R._common_ids(te)) 
Mc = M[comp(M)]
T3 = Mc.groupby("model_id").mean(numeric_only=True).sort_values("mae_z")
cols = ["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pte"]
T3[cols].to_csv(RES / "d25_table3.csv")
print(T3[cols].round(3).head(14).to_string())

# 쌍대 검정: 네 시즌 모델은 공통점, 네 시즌 미만(ETS)은 전체점에서 공유 시즌
Ma = MC.season_metrics(d_a, ctx)
short = [m for m in Ma.model_id.unique() if m not in full_ids and not m.startswith("peakaware")]
Mt = pd.concat([Mc, Ma[Ma.model_id.isin(short) | (Ma.model_id == OURS)
                    ].assign(model_id=lambda x: x.model_id)], ignore_index=True)
# ETS 비교용 우리 모델 행은 전체점 기준이어야 하므로 따로 붙인다
Rc = MC.compare(Mc, OURS)
Re = MC.compare(pd.concat([Ma[Ma.model_id.isin(short)], Ma[Ma.model_id == OURS]]), OURS)
Rall = pd.concat([Rc, Re], ignore_index=True)
# Holm은 지표 안에서 전체 비교군에 다시 건다
from statsmodels.stats.multitest import multipletests
Rall["p_holm"] = Rall.groupby("metric").p.transform(lambda p: multipletests(p.fillna(1), method="holm")[1])
Rall.to_csv(RES / "d25_table4.csv", index=False)
x = Rall[Rall.metric == "mae_z"].sort_values("delta")
print(len(x)); print(x[["comparator", "delta", "lo", "hi", "p", "p_holm", "p_tost", "seasons_ours_better"]].round(3).to_string(index=False))

# 호라이즌·연령군: 공통점, 시즌 평균
t = out[(out.split == "test") & mask & out.model_id.isin(R._common_ids(te))].copy()
t["ae"] = R._aez(t, ctx)
H = t.groupby(["model_id", "horizon", "fold"]).ae.mean().groupby(["model_id", "horizon"]).mean().unstack()
A = t.groupby(["model_id", "age_group", "fold"]).ae.mean().groupby(["model_id", "age_group"]).mean().unstack()
H.to_csv(RES / "d25_by_horizon.csv"); A.to_csv(RES / "d25_by_age.csv")
sel = [OURS, "ridge_anchor_tuned / baseline", "lightgbm_anchor_tuned / baseline", "colagnn / valsel@ens3"]
print(H.loc[sel].round(3)); print(A.loc[sel].round(3))
print("연령군별 최저:", A.idxmin().to_dict())
print("호라이즌별 최저:", H.idxmin().to_dict())
