"""Resume-friendly, fold-by-fold peak-pooling retraining on the paper protocol.

One process writes one variant/seed/fold file. Existing results are never
overwritten, and a completed fold is saved immediately.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from improve_stage2 import VARIANTS
from loss_zoo import conditions
from splits import make_folds
from train import DEVICE, RES, TrainConfig, run_fold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=sorted(VARIANTS))
    parser.add_argument("--condition", default="A_mse", choices=dict(conditions()))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--folds", default="F2,F3,F4,F5")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    wanted_folds = set(args.folds.split(","))
    folds = [f for f in make_folds(nested=True) if f.fold_id in wanted_folds]
    if {f.fold_id for f in folds} != wanted_folds:
        raise ValueError(f"Unknown folds: {wanted_folds - {f.fold_id for f in folds}}")
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    train_extra, model_extra = VARIANTS[args.variant]
    ablation = {"pretrain_sources": best["pretrain_sources"], **model_extra}
    family = f"peakaware_{args.variant}"
    ablation["_name"] = f"{family}__{args.condition}"
    condition = dict(conditions())[args.condition]
    cfg = TrainConfig(**{**{k: v for k, v in best.items() if k != "pretrain_sources"},
                         **train_extra, "protocol": "P1b_realtime", "nested_folds": True,
                         **condition})
    out_dir = RES / "peak_pool_retrain_1102"
    out_dir.mkdir(exist_ok=True)
    print(f"device={DEVICE}, variant={args.variant}, condition={args.condition}", flush=True)
    for seed in seeds:
        for fold in folds:
            target = out_dir / f"{args.variant}__{args.condition}__{fold.fold_id}__s{seed}.csv"
            if target.exists():
                print(f"skip completed {target.name}", flush=True)
                continue
            print(f"start {fold.fold_id} seed={seed}", flush=True)
            rows = run_fold(fold, cfg, ablation, seed, verbose=True, splits=("val", "cal", "test"))
            df = pd.DataFrame(rows)
            if df.empty:
                raise RuntimeError(f"No predictions for {fold.fold_id} seed {seed}")
            df["family"], df["condition"] = family, args.condition
            df["loss"] = condition["loss_name"]
            df["lam"], df["q"] = condition.get("peak_area_weight", 0.0), condition.get("pinball_q", np.nan)
            df["protocol"] = "P1b_realtime"
            tmp = target.with_suffix(".csv.tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(target)
            print(f"saved {target.name}: {len(df)} rows", flush=True)


if __name__ == "__main__":
    main()
