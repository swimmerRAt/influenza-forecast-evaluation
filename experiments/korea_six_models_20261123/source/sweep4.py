"""개선 탐색 2차 — 확정 설정(anchor + multi 사전학습) 위에서.
선택 기준은 **검증셋 MAE**. 테스트셋은 최종 보고에만 사용.
"""
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

BASE_MODEL = dict(pretrain_sources=["multi"])
BASE_TRAIN = dict(anchor=True)

V = {
    # 입력 창 길이
    "T1_L26":        (dict(), dict(seq_len=26)),
    "T2_L36":        (dict(), dict(seq_len=36)),
    # 학습 예산 / 정규화
    "T3_L26_pre200": (dict(), dict(seq_len=26, pretrain_epochs=200)),
    "T4_L26_drop35": (dict(dropout=0.35), dict(seq_len=26)),
    # 용량
    "T5_L26_d96":    (dict(d_model=96, ff_dim=96), dict(seq_len=26)),
    # patch 길이
    "T6_L26_p8":     (dict(), dict(seq_len=26, patch_len=8)),
}


def main(names=None, seeds=(0,)):
    names = names or list(V)
    out = []
    for name in names:
        mo, to = V[name]
        tcfg = TrainConfig(**{**BASE_TRAIN, **to})
        t0 = time.time()
        df = run_config(name, {**BASE_MODEL, **mo}, tcfg=tcfg, seeds=seeds,
                        splits=("val", "test"))
        df["variant"] = name
        out.append(df)
        v, t = df[df.split == "val"], df[df.split == "test"]
        print(f"  >> {name:18s} VAL={np.mean(np.abs(v.y_pred-v.y_true)):7.3f}  "
              f"(TEST={np.mean(np.abs(t.y_pred-t.y_true)):7.3f})  {time.time()-t0:.0f}s",
              flush=True)
    d = pd.concat(out, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    d.to_csv(RES / f"sweep4_variants_{tag}.csv", index=False)
    print("\n=== 검증셋 기준 순위 ===")
    print((d[d.split == "val"].assign(ae=lambda x: (x.y_pred - x.y_true).abs())
           .groupby("variant").ae.mean().sort_values().round(3).to_string()))
    return d


if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    main(ns)
