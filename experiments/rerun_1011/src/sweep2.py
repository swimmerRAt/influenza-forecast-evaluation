"""2차 설정 탐색 — 1차에서 고른 변환 위에 사전학습 소스/용량/정규화를 검증셋 기준으로 비교."""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES

def variants(base):
    return {
        "W0_ref":          (dict(),                                  {}),
        "W1_multi_pre":    (dict(pretrain_sources=["multi"]),        {}),
        "W2_multi_hk_us":  (dict(pretrain_sources=["multi","hk","us"]), {}),
        "W3_small":        (dict(d_model=32, ff_dim=32, n_layers=2, head_hidden=[32,16]), {}),
        "W4_multi_small":  (dict(pretrain_sources=["multi"], d_model=32, ff_dim=32,
                                 n_layers=2, head_hidden=[32,16]), {}),
        "W5_multi_L26":    (dict(pretrain_sources=["multi"]),        dict(seq_len=26)),
        "W6_multi_drop":   (dict(pretrain_sources=["multi"], dropout=0.35), {}),
    }

def main(base_cfg, names=None, seeds=(0,)):
    V = variants(base_cfg)
    names = names or list(V)
    out = []
    for name in names:
        mo, to = V[name]
        tcfg = TrainConfig(**{**base_cfg, **to})
        t0 = time.time()
        df = run_config(name, dict(mo), tcfg=tcfg, seeds=seeds, splits=("val", "test"))
        df["variant"] = name; out.append(df)
        v = df[df.split == "val"]; t = df[df.split == "test"]
        print(f"  >> {name:18s} VAL MAE={np.mean(np.abs(v.y_pred-v.y_true)):7.3f}  "
              f"(참고 TEST={np.mean(np.abs(t.y_pred-t.y_true)):7.3f})  {time.time()-t0:.0f}s", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_csv(RES / "sweep2_variants.csv", index=False)
    print("\n=== 검증셋 기준 순위 ===")
    print((d[d.split=="val"].assign(ae=lambda x:(x.y_pred-x.y_true).abs())
           .groupby("variant").ae.mean().sort_values().round(3).to_string()))
    return d

if __name__ == "__main__":
    base = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    ns = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    main(base, ns)
