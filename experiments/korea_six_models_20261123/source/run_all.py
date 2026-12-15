"""최종 실험 일괄 실행 (설계서 §10 Phase 2–5).

사용: python3 src/run_all.py '{"log_target":true,"anchor":true}' 0,1,2
확정된 base 설정으로 베이스라인·본 모델·ablation을 동일 조건에서 재실행한다.
"""
import sys, json, time, subprocess
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES
import baselines as B
import dl_baselines as DB
import run_ablations as A


def main(base_cfg, seeds, do=("baselines", "dl", "model", "ablation")):
    """base_cfg 중 모델 오버라이드(pretrain_sources 등)는 분리해서 run_config로 전달."""
    t0 = time.time()
    MODEL_KEYS = {"pretrain_sources", "d_model", "ff_dim", "n_layers", "head_hidden",
                  "use_revin", "use_cross_var_attn", "pretrain"}
    model_over = {k: v for k, v in base_cfg.items() if k in MODEL_KEYS}
    train_cfg = {k: v for k, v in base_cfg.items() if k not in MODEL_KEYS}
    tcfg = TrainConfig(**train_cfg)

    if "baselines" in do:
        print("\n### Tier 0-1 베이스라인 ###", flush=True)
        B.main(seq_len=tcfg.seq_len)

    if "dl" in do:
        print("\n### Tier 2 딥러닝 베이스라인 ###", flush=True)
        DB.main(seeds=seeds, base_cfg=train_cfg)

    if "model" in do:
        print("\n### Peak-Aware PatchTST (제안 모델) ###", flush=True)
        df = run_config("peakaware", dict(model_over), tcfg=tcfg, seeds=seeds, splits=("test",))
        df.to_csv(RES / "preds_peakaware.csv", index=False)
        print(f"  TEST MAE={np.abs(df.y_pred-df.y_true).mean():.3f}", flush=True)

    if "ablation" in do:
        print("\n### Ablation ###", flush=True)
        A.main(base_cfg, seeds=seeds)

    print(f"\n전체 완료 ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    sd = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2)
    do = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("baselines", "dl", "model", "ablation")
    main(cfg, sd, do)
