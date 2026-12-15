"""peak-aware 손실 가중치 민감도 → 전체 정확도 vs 피크 정확도 파레토 곡선 (설계서 §6.2, Fig 5).

논문의 핵심 주장을 한 장으로 보여주는 실험:
peak-aware 손실을 강하게 걸수록 피크 과소예측 편향은 줄고 전체 MAE는 다소 손해를 본다.
그 교환비를 명시적으로 제시한다.
"""
import sys, json, time, os
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

GRID = {
    "peak_area_weight":  [0.0, 0.1, 0.4, 2.0],
    "overestimate_weight": [0.0, 0.3, 0.6],
    "peak_area_threshold": [0.75, 0.85, 0.95],
}


def main(base_cfg, which="peak_area_weight", seeds=(0,)):
    rows = []
    for v in GRID[which]:
        cfg = dict(base_cfg); cfg[which] = v
        name = f"P_{which}_{v}"
        t0 = time.time()
        df = run_config(name, {}, tcfg=TrainConfig(**cfg), seeds=seeds, splits=("test",))
        df["param"] = which; df["value"] = v
        rows.append(df)
        print(f"  >> {name:32s} MAE={np.abs(df.y_pred-df.y_true).mean():7.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    d = pd.concat(rows, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    d.to_csv(RES / f"preds_pareto_{which}_fix{tag}.csv", index=False)
    print(f"저장 → preds_pareto_{which}_fix{tag}.csv")
    return d


if __name__ == "__main__":
    base = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    which = sys.argv[2] if len(sys.argv) > 2 else "peak_area_weight"
    sd = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (0,)
    main(base, which, sd)
