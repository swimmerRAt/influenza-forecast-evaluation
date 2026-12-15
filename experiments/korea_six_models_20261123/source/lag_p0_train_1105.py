"""P0 hindcast retraining for the four-model publication-lag comparison.

Each output is one complete condition/seed (or the three Cola-GNN seeds), so
an interrupted queue can be restarted without repeating completed work.
The P1b files and the frozen prospective experiment are never touched.
"""
import argparse
from pathlib import Path

import pandas as pd

from train import RES


PROTO = "P0_hindcast"
SEEDS = range(5)
ARMS = range(1, 5)


def complete(path: Path, seeds, conditions=None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        d = pd.read_csv(path, usecols=["seed", "condition", "fold", "split", "protocol"])
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return False
    if d.empty or set(d.protocol) != {PROTO}:
        return False
    if set(d.seed) != set(seeds):
        return False
    if conditions is not None and set(d.condition) != set(conditions):
        return False
    return d[d.split.eq("test")].groupby("seed").fold.nunique().eq(4).all()


def run_patchtst():
    import loss_zoo as LZ

    for condition, _ in LZ.conditions():
        for seed in SEEDS:
            tag = f"_lag1105_patch_{condition}_s{seed}"
            path = RES / f"preds_losszoo_{PROTO}{tag}.csv"
            if complete(path, [seed], [condition]):
                print("SKIP", path.name, flush=True)
                continue
            print("START PatchTST", condition, seed, flush=True)
            LZ.main(("patchtst_vanilla",), (seed,), PROTO,
                    conds=[condition], tag=tag)
            if not complete(path, [seed], [condition]):
                raise RuntimeError(f"incomplete output: {path}")




def run_colagnn():
    import colagnn_run as CG

    path = RES / f"preds_losszoo_{PROTO}_colagnn.csv"
    if complete(path, range(3), ["A_mse"]):
        print("SKIP", path.name, flush=True)
        return
    print("START Cola-GNN", flush=True)
    CG.main(PROTO, seeds=(0, 1, 2))
    if not complete(path, range(3), ["A_mse"]):
        raise RuntimeError(f"incomplete output: {path}")


def run_ppformer(arms=ARMS):
    import improve_stage2 as S

    for arm in arms:
        for seed in SEEDS:
            tag = f"_lag1105_s{seed}"
            path = RES / f"preds_losszoo_{PROTO}_s2_cj_A{arm}{tag}.csv"
            if complete(path, [seed], ["C_pinball75"]):
                print("SKIP", path.name, flush=True)
                continue
            print("START PP-Former", arm, seed, flush=True)
            S.run(f"cj_A{arm}", ["C_pinball75"], proto=PROTO,
                  seeds=(seed,), tag=tag)
            if not complete(path, [seed], ["C_pinball75"]):
                raise RuntimeError(f"incomplete output: {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("patchtst", "colagnn", "ppformer"))
    p.add_argument("--arm", type=int, choices=ARMS,
                   help="Run only one PP-Former data arm; allows independent parallel lanes")
    args = p.parse_args()
    if args.model == "ppformer":
        run_ppformer((args.arm,) if args.arm is not None else ARMS)
    else:
        {"patchtst": run_patchtst,
         "colagnn": run_colagnn}[args.model]()
