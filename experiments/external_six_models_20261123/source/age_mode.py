"""연령 처리 방식 비교 — 연령별 분리 vs 통합.

  AG_pooled  : 6개 연령군을 한 모델로 학습 + 연령 임베딩 (현행)
  AG_noemb   : 6개 연령군 통합 학습, 연령 임베딩 없음  (연령 정보를 아예 안 씀)
  AG_perage  : 연령군마다 독립 모델 6개 (데이터 공유 없음)

세 방식 모두 **동일한 평가 시점**에서 비교되므로 공정하다.
학습 데이터량: pooled/noemb는 6배(약 1,260창), per_age는 각 연령군 몫(약 210창).
"""
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

BASE_M = dict(pretrain_sources=["multi"])
BASE_T = dict(anchor=True)

V = {
    "AG_pooled": dict(_age_mode="pooled"),
    "AG_noemb":  dict(_age_mode="no_emb"),
    "AG_perage": dict(_age_mode="per_age"),
}


def main(names=None, seeds=(0, 1, 2), peak_w=0.4):
    names = names or list(V)
    out = []
    for name in names:
        tcfg = TrainConfig(**BASE_T, peak_area_weight=peak_w)
        t0 = time.time()
        df = run_config(name, {**BASE_M, **V[name]}, tcfg=tcfg, seeds=seeds, splits=("test",))
        out.append(df)
        per = df.groupby("seed").apply(
            lambda g: np.abs(g.y_pred - g.y_true).mean(), include_groups=False)
        print(f"  >> {name:12s} MAE={per.mean():7.4f} ± {per.std(ddof=1):5.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    d = pd.concat(out, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    sfx = "_s" + str(min(seeds)) + "-" + str(max(seeds))
    d.to_csv(RES / f"preds_agemode_{tag}{sfx}.csv", index=False)
    print(f"저장 → preds_agemode_{tag}{sfx}.csv ({len(d)} rows)")
    return d


if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1].strip() else None
    sd = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2)
    main(ns, sd)
