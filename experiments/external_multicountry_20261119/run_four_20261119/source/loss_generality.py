"""논문 핵심 실험 — 비대칭 peak 가중 손실의 **모델 무관 범용성**.

주장: "이 손실은 아키텍처와 무관하게 피크 과소예측 편향을 줄인다."

설계: 서로 다른 모델 계열에 **동일한 손실**을 λ를 바꿔가며 적용하고,
      λ에 따른 High-ILI 편향의 단조 감소(dose-response)를 확인한다.

모델 계열:
  - 선형 계열   : DLinear, NLinear
  - 순환 계열   : LSTM, GRU
  - Transformer : PatchTST(vanilla), 제안 모델
  - 트리 계열   : LightGBM (peak_loss_baselines.py에서 별도 수행)
"""
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import dl_baselines as DB
from train import RES

LAMBDAS = [0.0, 0.1, 0.4, 1.0, 2.0]


def main(models=("dlinear", "lstm", "gru", "nlinear"), lams=None, seeds=(0, 1, 2)):
    lams = lams or LAMBDAS
    out = []
    for lam in lams:
        cfg = dict(anchor=True, peak_loss_baseline=(lam > 0), peak_area_weight=lam)
        for m in models:
            t0 = time.time()
            df = DB.main(names=[m], seeds=seeds, base_cfg=cfg, suffix=f"_L{lam}")
            out.append(df)
            print(f"  >> {m}_L{lam:<4} MAE={np.abs(df.y_pred-df.y_true).mean():7.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
    d = pd.concat(out, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    d.to_csv(RES / f"preds_lossgen_{tag}.csv", index=False)
    print(f"저장 → preds_lossgen_{tag}.csv ({len(d)} rows)")
    return d


if __name__ == "__main__":
    ms = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1].strip() \
        else ("dlinear", "lstm", "gru", "nlinear")
    ls = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
    sd = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (0, 1, 2)
    main(ms, ls, sd)
