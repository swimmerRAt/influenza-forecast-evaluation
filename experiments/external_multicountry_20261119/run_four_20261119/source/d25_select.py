"""D25 단계 A 선택 — 교차변수 어텐션 제거판 대 다중스케일 제거판.

규칙 (docs/experiment_log.md D25, 결과 확인 전 고정)
  A_mse · 시드 0·1·2 앙상블의 검증(tune) 시즌 mae_z, 폴드별 평균 후 4폴드 평균.
  낮은 쪽 채택. 차이 < 0.001이면 파라미터가 적은 쪽.
출력: results/d25_stageA.json
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

PROTO = "P1b_realtime"
CANDS = ("nocross", "nomulti")
KEYS = ["fold", "age_group", "horizon", "target_idx"]


def val_score(v, ctx):
    d = pd.read_csv(RES / f"preds_losszoo_{PROTO}_s2_d3_{v}.csv")
    d = d[(d.split == "val") & (d.condition == "A_mse")]
    assert sorted(d.seed.unique()) == [0, 1, 2], d.seed.unique()
    e = d.groupby(KEYS).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index()
    e["ae_z"] = (e.y_pred - e.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(e.fold, e.age_group)]
    per_fold = e.groupby("fold").ae_z.mean()
    return float(per_fold.mean()), per_fold.round(4).to_dict()


if __name__ == "__main__":
    ctx = E._fold_ctx()
    res = {v: val_score(v, ctx) for v in CANDS}
    a, b = res["nocross"][0], res["nomulti"][0]
    if abs(a - b) < 0.001:
        # 파라미터 수: 교차변수 어텐션 블록(폭 16, 헤드 2)이 다중스케일 대체 선형층보다 작다고
        # 단정할 수 없으므로 동점이면 로그에 남기고 사람이 판단하도록 멈춘다.
        win = None
    else:
        win = "nocross" if a < b else "nomulti"
    out = {"rule": "A_mse seeds0-2 ens, val mae_z fold-mean", "scores": res, "selected": win}
    (RES / "d25_stageA.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(win or "TIE")
