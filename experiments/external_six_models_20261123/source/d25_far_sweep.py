"""far_sweep.py와 같은 규칙(보정 시즌에서 배수 적합, 목표 FAR 4종)을 공정 공통점(D27)·새 제안 구성에 적용."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E, rank_p1b as R
from train import RES

CELL = ["fold", "age_group", "horizon", "date"]
IDS = [R.OURS, "ridge_anchor_tuned / baseline", "lightgbm_anchor_tuned / baseline", "colagnn / valsel@ens3"]
out, pick, ctx = R.build("P1b_realtime")
te = out[out.split == "test"]
keep = R._common_keep(te[te.model_id.isin(R._full_season_models(te))])
rows = []
for mid in IDS:
    g = out[out.model_id == mid]
    cal = g[g.split == "cal"]
    t_ = g[(g.split == "test")]
    t_ = t_[pd.MultiIndex.from_frame(t_[CELL]).isin(keep)]
    for t in (0.05, 0.10, 0.15, 0.20):
        m = E._fit_thr_mult(cal, ctx, target=t)
        thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(t_.fold, t_.age_group)])
        r = E._ops(t_.y_true.values >= thr, t_.y_pred.values >= thr * m, "t")
        r.update(model_id=mid, target_far=t); rows.append(r)
D = pd.DataFrame(rows); D.to_csv(RES / "d25_far_sweep.csv", index=False)
for c in ("rec_t", "far_t"):
    print(c); print(D.pivot(index="model_id", columns="target_far", values=c).round(3).to_string())
