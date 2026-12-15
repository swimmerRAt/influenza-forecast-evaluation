"""외삽 강건성 개선 탐색 — 전례 없는 피크 구간의 약점 해소가 목표.
선택 기준은 검증셋 MAE (F5의 검증 시즌 2024가 전례 없는 피크를 포함)."""
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

BASE_M = dict(pretrain_sources=["multi"])
BASE_T = dict(anchor=True)

V = {
    "U0_ref":            (dict(), dict()),
    "U1_revin":          (dict(force_revin=True, use_revin=True), dict()),
    "U2_revin_affine0":  (dict(force_revin=True, use_revin=True, revin_affine=False), dict()),
    "U3_peakw02":        (dict(), dict(peak_area_weight=0.2)),
    "U4_revin_peakw02":  (dict(force_revin=True, use_revin=True), dict(peak_area_weight=0.2)),
    "U5_clip3":          (dict(), dict(clip_mult=3.0)),
}

def main(names=None, seeds=(0,)):
    names = names or list(V)
    out = []
    for name in names:
        mo, to = V[name]
        tcfg = TrainConfig(**{**BASE_T, **to})
        t0 = time.time()
        df = run_config(name, {**BASE_M, **mo}, tcfg=tcfg, seeds=seeds, splits=("val","test"))
        df["variant"] = name; out.append(df)
        v, t = df[df.split=="val"], df[df.split=="test"]
        print(f"  >> {name:18s} VAL={np.mean(np.abs(v.y_pred-v.y_true)):7.3f}  "
              f"(TEST={np.mean(np.abs(t.y_pred-t.y_true)):7.3f})  {time.time()-t0:.0f}s", flush=True)
    d = pd.concat(out, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES","x")
    d.to_csv(RES / f"sweep5_variants_{tag}.csv", index=False)
    print("\n=== 검증셋 기준 순위 ===")
    print((d[d.split=="val"].assign(ae=lambda x:(x.y_pred-x.y_true).abs())
           .groupby("variant").ae.mean().sort_values().round(3).to_string()))
    return d

if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    main(ns)
