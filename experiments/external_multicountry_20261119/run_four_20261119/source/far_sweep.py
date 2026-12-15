"""목표 FAR을 바꿔가며 경보 성능을 다시 계산한다 (사전등록 D18).

왜 필요한가 — 목표 FAR=0.15는 문헌의 특이도 0.85에서 온 값이지만 표준은 아니다.
"0.15에서만 유리한 결과"라는 의심을 없애려면 여러 작동점에서 순위가 유지되는지 보여야 한다.
재학습 없이 저장된 예측만 다시 읽는다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

TARGETS = (0.05, 0.10, 0.15, 0.20)


def run(proto="P1_realtime"):
    ctx = E._fold_ctx()
    d = pd.read_csv(RES / f"preds_improve_{proto}_final.csv", parse_dates=["date"])
    d["model_id"] = d.family + " / " + d.condition
    b = RES / f"preds_baselines_{proto}.csv"
    if b.exists():
        bb = pd.read_csv(b, parse_dates=["date"])
        bb["model_id"] = bb.family + " / " + bb.condition
        d = pd.concat([d, bb], ignore_index=True)
    rows = []
    for mid, g in d.groupby("model_id"):
        cal, te = g[g.split == "cal"], g[g.split == "test"]
        if len(te) == 0 or len(cal) == 0:
            continue
        for t in TARGETS:
            m = E._fit_thr_mult(cal, ctx, target=t)          # 보정 시즌에서만 적합
            thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(te.fold, te.age_group)])
            lab, al = te.y_true.values >= thr, te.y_pred.values >= thr * m
            r = E._ops(lab, al, "t"); r.update(model_id=mid, target_far=t, thr_mult=m)
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(RES / f"far_sweep_{proto}.csv", index=False)
    pd.set_option("display.width", 220)
    for c, name in (("rec_t", "재현율"), ("far_t", "실측 FAR")):
        print(f"\n=== {name} (행=모델, 열=목표 FAR) ===")
        print(R.pivot(index="model_id", columns="target_far", values=c).round(3).to_string())
    return R


if __name__ == "__main__":
    run()
