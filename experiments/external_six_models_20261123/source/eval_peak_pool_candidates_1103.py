"""Matched 26-system peak-token comparison on the paper's nested folds.

All three arms use A_mse and seeds 0, 1, 2. Rank candidates on each fold's
tuning season. Test scores are reported separately and never used to select an
arm. The original predictions are preserved; new arms come from the resume
friendly per-fold retraining directory.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import _fold_ctx


RES = Path(__file__).resolve().parent.parent / "results"
PARTS = RES / "peak_pool_retrain_1102"
KEY = ["fold", "age_group", "horizon", "target_idx", "split"]
ARMS = ("original", "nopeak", "recentdiverse")
FOLDS = ("F2", "F3", "F4", "F5")
SEEDS = (0, 1, 2)


def _ensemble(frame, arm):
    if frame.duplicated(KEY + ["seed"]).any():
        raise ValueError(f"{arm}: duplicate seed prediction")
    grouped = frame.groupby(KEY, as_index=False, observed=True).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
        n_seed=("seed", "nunique"), y_min=("y_true", "min"),
        y_max=("y_true", "max"))
    if not (grouped.n_seed == len(SEEDS)).all():
        raise ValueError(f"{arm}: some predictions lack three seeds")
    if not np.allclose(grouped.y_min, grouped.y_max):
        raise ValueError(f"{arm}: inconsistent targets across seeds")
    return grouped[KEY + ["y_true", "y_pred"]].assign(arm=arm)


def load(arms=ARMS):
    source = RES / "preds_losszoo_P1b_realtime_s2_d3_nocross.csv"
    raw = pd.read_csv(source, dtype={"age_group": str})
    raw = raw[(raw.family == "peakaware_d3_nocross") &
              (raw.condition == "A_mse") & raw.seed.isin(SEEDS)]
    frames = [_ensemble(raw, "original")]
    for name in arms[1:]:
        files = [PARTS / f"d3_nocross_{name}__A_mse__{fold}__s{seed}.csv"
                 for seed in SEEDS for fold in FOLDS]
        missing = [p.name for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} runs missing: {missing}")
        raw = pd.concat([pd.read_csv(p, dtype={"age_group": str}) for p in files],
                        ignore_index=True)
        frames.append(_ensemble(raw, name))
    all_arms = pd.concat(frames, ignore_index=True)
    counts = all_arms.groupby(KEY, observed=True).arm.nunique()
    if not (counts == len(arms)).all() or len(counts) * len(arms) != len(all_arms):
        raise ValueError("Arms do not share the same prediction points")
    targets = all_arms.groupby(KEY, observed=True).y_true.agg(["min", "max"])
    if not np.allclose(targets["min"], targets["max"]):
        raise ValueError("Targets differ across arms")
    return all_arms


def score(frame):
    ctx = _fold_ctx(nested=True)
    d = frame.copy()
    d["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(d.fold, d.age_group)]
    d["ae_z"] = (d.y_pred - d.y_true).abs() / d.sd
    cell = d.groupby(["arm", "split", "fold", "age_group", "horizon"],
                     observed=True).ae_z.mean().reset_index()
    season = cell.groupby(["arm", "split", "fold"], observed=True).ae_z.mean().reset_index()
    return season


def secondary(frame):
    """Peak-specific diagnostics, averaged equally over age/horizon cells."""
    ctx = _fold_ctx(nested=True)
    rows = []
    for (arm, split, fold, age, horizon), g in frame.groupby(
            ["arm", "split", "fold", "age_group", "horizon"], observed=True):
        g = g.sort_values("target_idx")
        y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        c = ctx[(fold, age)]
        high = y >= c["high"]
        rows.append(dict(
            arm=arm, split=split, fold=fold, age_group=age, horizon=horizon,
            high_smae=float(np.abs(p[high] - y[high]).mean() / c["sd"]) if high.any() else np.nan,
            high_bias=float((p[high] - y[high]).mean() / c["sd"]) if high.any() else np.nan,
            peak_amplitude_error=float(abs(p.max() - y.max()) / max(y.max(), 1e-8)),
            peak_timing_error=float(abs(np.argmax(p) - np.argmax(y)))))
    cell = pd.DataFrame(rows)
    return cell.groupby(["arm", "split", "fold"], observed=True)[
        ["high_smae", "high_bias", "peak_amplitude_error", "peak_timing_error"]].mean().reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-adaptive", action="store_true")
    parser.add_argument("--include-softpeak", action="store_true")
    parser.add_argument("--arms", help="Comma-separated arms after original, e.g. nopeak,phasepeak")
    parser.add_argument("--tag", help="Output filename tag when --arms is used")
    args = parser.parse_args()
    arms = (("original",) + tuple(args.arms.split(",")) if args.arms else
            ARMS + (("adaptive",) if args.include_adaptive else ()) +
            (("softpeak",) if args.include_softpeak else ()))
    if len(set(arms)) != len(arms) or "nopeak" not in arms:
        raise ValueError("Arms must be unique and include nopeak")
    frame = load(arms)
    season = score(frame)
    suffix = ("_" + (args.tag or "_".join(arms[1:])) if args.arms else
              ("_adaptive" if args.include_adaptive else "") +
              ("_softpeak" if args.include_softpeak else ""))
    season.to_csv(RES / f"peak_pool_candidates_1103_seasons{suffix}.csv", index=False)
    sec = secondary(frame)
    sec.to_csv(RES / f"peak_pool_candidates_1103_secondary{suffix}.csv", index=False)
    wide = season.pivot(index=["split", "fold"], columns="arm", values="ae_z")
    print("Season sMAE (lower is better):")
    print(wide.round(5).to_string())
    val = wide.loc["val"]
    selected = val.idxmin(axis=1)
    print("\nTuning-season choice by fold:", selected.to_dict())
    test = wide.loc["test"]
    chosen = pd.Series({fold: test.loc[fold, arm] for fold, arm in selected.items()})
    print("Mean test sMAE:", test.mean().round(5).to_dict())
    print("Tuning-selected mean test sMAE:", round(chosen.mean(), 5))
    print("Selected minus nopeak by fold:",
          (chosen - test.nopeak).round(5).to_dict())
    print("\nTest peak diagnostics (cell/season means):")
    print(sec[sec.split == "test"].groupby("arm")[
        ["high_smae", "high_bias", "peak_amplitude_error", "peak_timing_error"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
