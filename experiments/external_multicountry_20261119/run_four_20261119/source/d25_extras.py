"""원고 0926판 보조 수치: 피크 지표(high_mae·pie·pte), 셀 승수, 실현 FAR 범위, 미선택 변형·어텐션 복원 행."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E, rank_p1b as R, model_compare as MC
from train import RES

CELL = ["fold", "age_group", "horizon", "date"]
out, pick, ctx = R.build("P1b_realtime")
te = out[out.split == "test"]
full = R._full_season_models(te)
keep = R._common_keep(te[te.model_id.isin(full)])
mask = pd.MultiIndex.from_frame(out[CELL]).isin(keep)
d = out[(out.split == "test") & mask].copy(); d["seed"] = 0
d["family"] = d.model_id.str.split(" / ").str[0]; d["condition"] = d.model_id.str.split(" / ").str[1]
if "target_idx" not in d: d["target_idx"] = 0
C = E.cell_table(d, ctx); C["model_id"] = C.family + " / " + C.condition
O, RI = R.OURS, "ridge_anchor_tuned / baseline"
S = C.groupby(["model_id", "fold"])[["high_mae", "pie", "pte"]].mean()
for k in ("high_mae", "pie", "pte"):
    a, b = S.loc[O][k], S.loc[RI][k]
    print(f"{k}: ours {a.mean():.3f} ridge {b.mean():.3f}  p={stats.ttest_rel(a,b).pvalue:.2f} "
          f"ours better {(a<b).sum()}/4")
# 셀 승수 (시즌×연령 24셀) — 딥러닝 비교군
g = C.groupby(["model_id", "fold", "age_group"]).mae_z.mean().unstack("model_id")
dl = [m for m in g.columns if m.split(" / ")[1].startswith("valsel") and m != O]
w = {m: int((g[m] > g[O]).sum()) for m in dl}
print("cell wins vs DL:", w)
w2 = {m: int((g[m] > g[O]).sum()) for m in [RI, "lightgbm_anchor_tuned / baseline"]}
print("cell wins vs classical:", w2)
# 실현 FAR 범위 (목표 0.15, 비교군 전체)
M = MC.season_metrics(out[(out.split != "test") | mask].assign(seed=0), ctx)
M = M[M.model_id.isin(R._common_ids(te))]
f = M.groupby("model_id").far_mfar.mean()
print("realized FAR range comparators:", f.drop(O).min().round(3), f.drop(O).max().round(3))
# 미선택 변형·어텐션 복원(드롭아웃 0.3, 증강 없음, A_mse 시드 0-2)
Md = MC.season_metrics(out[(out.split != "test") | mask].assign(seed=0), ctx)
for m in ["peakaware / A_mse@ens5"]:
    print(m, Md[Md.model_id == m][["mae_z", "mae", "rec_mfar", "auc_cell", "high_bias_z"]].mean().round(3).to_dict())
