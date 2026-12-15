"""통합 설정 탐색 (누수·peak 손실 의미 수정 반영). 선택 기준 = 검증셋 MAE."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

# (이름, 모델 오버라이드, 학습설정 오버라이드)
V = {
    "S1_anchor":             ({},                               dict(anchor=True)),
    "S2_log_anchor":         ({},                               dict(log_target=True, anchor=True)),
    "S3_anchor_multi":       (dict(pretrain_sources=["multi"]), dict(anchor=True)),
    "S4_loganchor_multi":    (dict(pretrain_sources=["multi"]), dict(log_target=True, anchor=True)),
    "S5_loganchor_multi_sm": (dict(pretrain_sources=["multi"], d_model=32, ff_dim=32,
                                   n_layers=2, head_hidden=[32, 16]),
                              dict(log_target=True, anchor=True)),
    "S6_loganchor_multiall": (dict(pretrain_sources=["multi", "hk", "us"]),
                              dict(log_target=True, anchor=True)),
    "S7_loganchor_L26":      (dict(pretrain_sources=["multi"]),
                              dict(log_target=True, anchor=True, seq_len=26)),
    "S8_loganchor_nopre":    (dict(pretrain=False),             dict(log_target=True, anchor=True)),
}


def main(names=None, seeds=(0,)):
    names = names or list(V)
    out = []
    for name in names:
        mo, to = V[name]
        tcfg = TrainConfig(**to)
        t0 = time.time()
        df = run_config(name, dict(mo), tcfg=tcfg, seeds=seeds, splits=("val", "test"))
        df["variant"] = name
        out.append(df)
        v, t = df[df.split == "val"], df[df.split == "test"]
        print(f"  >> {name:24s} VAL={np.mean(np.abs(v.y_pred - v.y_true)):7.3f}  "
              f"(TEST={np.mean(np.abs(t.y_pred - t.y_true)):7.3f})  {time.time() - t0:.0f}s",
              flush=True)
    d = pd.concat(out, ignore_index=True)
    import os
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    d.to_csv(RES / f"sweep3_variants_{tag}.csv", index=False)
    print("\n=== 검증셋 기준 순위 ===")
    print((d[d.split == "val"].assign(ae=lambda x: (x.y_pred - x.y_true).abs())
           .groupby("variant").ae.mean().sort_values().round(3).to_string()))
    return d


if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    main(ns)
