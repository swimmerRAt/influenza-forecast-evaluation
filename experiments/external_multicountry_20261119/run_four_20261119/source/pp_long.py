"""사전학습 길이 연장 시험 (2026-10-10, docs/protocol_1010_linanchor.md §7).

기존 PP-Former 와 같고 사전학습 최대 epoch 만 150 → 400. 출력 results/preds_long_{proto}_{arch}{tag}.csv
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES
from loss_zoo import conditions
from improve_stage2 import VARIANTS

PRE_EPOCHS = 400


def run(arch, conds, proto="P1b_realtime", seeds=(0,), tag=""):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[arch]
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    out_p = RES / f"preds_long_{proto}_{arch}{tag}.csv"
    parts, cmap, t0 = [], dict(conditions()), time.time()
    for c in conds:
        tcfg = TrainConfig(**{**tkw, **t_extra, "protocol": proto, "nested_folds": True,
                              "pretrain_epochs": PRE_EPOCHS, **cmap[c]})
        df = run_config(f"pplong_{arch}__{c}", ablation, tcfg=tcfg, seeds=seeds, splits=("val", "cal", "test"))
        df["family"] = f"pplong_{arch}"; df["condition"] = c; df["protocol"] = proto
        parts.append(df)
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        v = df[df.split == "val"]
        print(f"  >> pplong_{arch} {c} seeds={seeds} valMAE={np.abs(v.y_pred - v.y_true).mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2].split(","), seeds=tuple(int(s) for s in sys.argv[3].split(",")),
        tag=sys.argv[4] if len(sys.argv) > 4 else "")
