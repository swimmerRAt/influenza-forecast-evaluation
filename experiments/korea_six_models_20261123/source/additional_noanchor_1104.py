"""Matched 69-system anchor ablation on already opened Korean seasons.

One arm/seed per invocation. The architecture, data arm, objective, and epoch
budget match the final PP-Former; only the target changes from an increment
to an absolute level. RevIN remains disabled in both arms. The separate
results directory prevents manuscript aggregation from reading this arm.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from improve_stage2 import VARIANTS
from loss_zoo import conditions
from train import RES, TrainConfig, run_config

OUT = RES / "additional_1104" / "noanchor"
PROTO = "P1b_realtime"


def main(arm, seed):
    if arm not in (1, 2, 3, 4) or seed not in range(5):
        raise ValueError("arm must be 1..4, seed 0..4")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"noanchor_A{arm}_s{seed}.csv"
    if out.exists():
        print("exists", out)
        return
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[f"cj_A{arm}"]
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    cfg = TrainConfig(**{**tkw, **t_extra, "anchor": False, "protocol": PROTO,
                         "nested_folds": True, **dict(conditions())["C_pinball75"]})
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra,
                "use_revin": False}
    name = f"additional_noanchor_A{arm}"
    d = run_config(name, ablation, tcfg=cfg, seeds=(seed,), splits=("val", "cal", "test"))
    d["family"] = name
    d["condition"] = "C_pinball75"
    d["protocol"] = PROTO
    d.to_csv(out, index=False)
    print(f"saved {out} rows={len(d)}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
