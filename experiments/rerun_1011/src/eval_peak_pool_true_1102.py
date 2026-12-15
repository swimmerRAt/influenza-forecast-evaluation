"""Matched full-pathway ablation of the final point ensemble.

Run only after cj_A1..A4_nopeak have been retrained with five seeds and the
C_pinball75 objective. Each arm must match its original training data and
settings except for use_peak_preserving_pool=False and peak_residual_weight=0.
This is developmental evidence because the Korean test seasons were opened.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import _fold_ctx


RES = Path(__file__).resolve().parent.parent / "results"
K = ["fold", "age_group", "horizon", "target_idx", "split"]
FAMILIES = [f"peakaware_cj_A{i}" for i in range(1, 5)]
G = np.round(np.arange(0.80, 1.41, 0.02), 2)


def load(require_nopeak=True):
    wanted = set(FAMILIES + ([f + "_nopeak" for f in FAMILIES] if require_nopeak else []))
    parts = []
    for path in sorted(RES.glob("preds_losszoo_P1b_realtime_s2_cj_A*.csv")):
        for chunk in pd.read_csv(path, usecols=K + ["family", "condition", "seed", "y_true", "y_pred"],
                                 chunksize=100_000):
            chunk = chunk[chunk.family.isin(wanted) & (chunk.condition == "C_pinball75")]
            if len(chunk):
                parts.append(chunk)
    raw = pd.concat(parts, ignore_index=True)
    counts = raw.groupby("family").seed.nunique()
    if set(counts.index) != wanted or not (counts == 5).all():
        raise ValueError(f"Need five seeds of all original and nopeak arms; found {counts.to_dict()}")
    arm = raw.groupby(["family"] + K).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"), n_seed=("seed", "nunique")
    ).reset_index()
    if not (arm.n_seed == 5).all():
        raise ValueError("Some arm cells are missing seeds")
    return arm


def ensemble(arm, families):
    sub = arm[arm.family.isin(families)]
    e = sub.groupby(K).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                           n_arm=("family", "nunique")).reset_index()
    if not (e.n_arm == 4).all():
        raise ValueError("Some ensemble cells are missing arms")
    return e.drop(columns="n_arm")


def fit_and_score(e, ctx, label, keep):
    e = e.copy()
    e["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(e.fold, e.age_group)]
    cal = e[e.split == "cal"]
    mult = {}
    for fold in sorted(e.fold.unique()):
        for horizon in (1, 2, 3, 4):
            g = cal[(cal.fold == fold) & (cal.horizon == horizon)]
            if g.empty:
                raise ValueError(f"Missing calibration data: {fold}, horizon {horizon}")
            scores = [((k * g.y_pred - g.y_true).abs() / g.sd).groupby(g.age_group).mean().mean()
                      for k in G]
            mult[(fold, horizon)] = float(G[np.argmin(scores)])
    te = e[e.split == "test"].copy()
    te = te[pd.MultiIndex.from_frame(te[["fold", "age_group", "horizon", "target_idx"]]).isin(keep)]
    if len(te) != 4690:
        raise ValueError(f"{label}: expected 4,690 shared test points, got {len(te)}")
    te["pred_cal"] = te.y_pred * [mult[(f, h)] for f, h in zip(te.fold, te.horizon)]
    te["ae_z"] = (te.pred_cal - te.y_true).abs() / te.sd
    fold = te.groupby(["fold", "age_group", "horizon"]).ae_z.mean().groupby(level=0).mean()
    val = e[e.split == "val"].copy()
    val["ae_z"] = (val.y_pred - val.y_true).abs() / val.sd
    val_fold = val.groupby(["fold", "age_group", "horizon"]).ae_z.mean().groupby(level=0).mean()
    return [dict(model=label, fold=f, val_smae_raw=float(val_fold[f]),
                 test_smae_calibrated=float(fold[f])) for f in sorted(fold.index)]


def main():
    arm = load()
    ctx = _fold_ctx(nested=True)
    baseline = pd.read_csv(RES / "preds_baselines_P1b_realtime.csv",
                           usecols=["model", "fold", "age_group", "horizon", "target_idx", "split"])
    baseline = baseline[(baseline.model == "persistence") & (baseline.split == "test")]
    keep = pd.MultiIndex.from_frame(baseline[["fold", "age_group", "horizon", "target_idx"]])
    rows = []
    for family in FAMILIES:
        rows += fit_and_score(arm[arm.family == family].drop(columns="family"), ctx, family, keep)
        nopeak = family + "_nopeak"
        rows += fit_and_score(arm[arm.family == nopeak].drop(columns="family"), ctx, nopeak, keep)
    rows += fit_and_score(ensemble(arm, FAMILIES), ctx, "four-variant original", keep)
    rows += fit_and_score(ensemble(arm, [f + "_nopeak" for f in FAMILIES]),
                          ctx, "four-variant nopeak", keep)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "peak_pool_true_ablation_1102.csv", index=False)
    print(out.groupby("model")[["val_smae_raw", "test_smae_calibrated"]].mean().round(4))
    orig = out[out.model == "four-variant original"].set_index("fold")
    off = out[out.model == "four-variant nopeak"].set_index("fold")
    print("Nopeak minus original by season:",
          (off.test_smae_calibrated - orig.test_smae_calibrated).round(4).to_dict())


if __name__ == "__main__":
    main()
