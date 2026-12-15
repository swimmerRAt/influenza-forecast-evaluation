"""설정 탐색 — 반드시 '검증셋' 기준으로 선택 (테스트셋 튜닝 금지, 설계서 §3.3)."""
import sys, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

VARIANTS = {
    "V0_base":            dict(),
    "V1_log":             dict(log_target=True),
    "V2_anchor":          dict(anchor=True),
    "V3_log_anchor":      dict(log_target=True, anchor=True),
    "V4_anchor_noloss":   dict(anchor=True, peak_area_weight=0.0, slope_weight=0.0),
    "V5_log_anchor_L26":  dict(log_target=True, anchor=True, seq_len=26),
}

def main(names=None, seeds=(0,)):
    names = names or list(VARIANTS)
    out = []
    for name in names:
        tcfg = TrainConfig(**VARIANTS[name])
        t0 = time.time()
        df = run_config(name, {}, tcfg=tcfg, seeds=seeds, splits=("val", "test"))
        df["variant"] = name
        out.append(df)
        v = df[df.split == "val"]; t = df[df.split == "test"]
        print(f"  >> {name:20s} VAL MAE={np.mean(np.abs(v.y_pred-v.y_true)):7.3f}  "
              f"(참고 TEST MAE={np.mean(np.abs(t.y_pred-t.y_true)):7.3f})  {time.time()-t0:.0f}s", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_csv(RES / "sweep_variants.csv", index=False)
    print("\n=== 검증셋 기준 순위 (선택 기준) ===")
    s = (d[d.split=="val"].assign(ae=lambda x:(x.y_pred-x.y_true).abs())
         .groupby("variant").agg(VAL_MAE=("ae","mean")).sort_values("VAL_MAE"))
    print(s.round(3).to_string())
    return d

if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    main(ns)
