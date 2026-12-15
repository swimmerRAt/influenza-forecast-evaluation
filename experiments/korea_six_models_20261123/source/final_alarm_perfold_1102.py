"""Audit the final four-variant alarm ensemble with fold-local calibration.

Reuses the shared test points of the primary comparison. The pooled threshold
reproduces the published retrospective result; the fold-local thresholds use
only the calibration season preceding each test season.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import _fold_ctx


RES = Path(__file__).resolve().parent.parent / "results"


FAMILIES = {f"peakaware_cj_A{i}" for i in range(1, 5)}
KEY = ["fold", "age_group", "horizon", "date", "split"]
CELL = ["fold", "age_group", "horizon", "date"]
FOLDS = ("F2", "F3", "F4", "F5")


def fit_threshold(cal, ctx, target=0.15):
    """Same bisection and negative-week FAR definition as eval_ext._fit_thr_mult."""
    if len(cal) < 20:
        return 1.0
    thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(cal.fold, cal.age_group)])
    lab = cal.y_true.to_numpy() >= thr
    pred = cal.y_pred.to_numpy()
    lo, hi = 0.2, 5.0
    for _ in range(40):
        mid = (lo + hi) / 2
        far = float(((pred >= mid * thr) & ~lab).sum() / max((~lab).sum(), 1))
        if far > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def load_alarm_ensemble():
    parts = []
    for path in sorted(RES.glob("preds_losszoo_P1b_realtime_s2_cj_A*.csv")):
        for chunk in pd.read_csv(
            path,
            usecols=KEY + ["family", "condition", "seed", "y_true", "y_pred"],
            chunksize=100_000,
        ):
            chunk = chunk[chunk.family.isin(FAMILIES) & (chunk.condition == "weight_hi_L0.4")]
            if len(chunk):
                parts.append(chunk)
    raw = pd.concat(parts, ignore_index=True)
    if raw.groupby("family").seed.nunique().to_dict() != {f: 5 for f in FAMILIES}:
        raise ValueError("Expected five seeds for each of the four variants")
    raw["date"] = pd.to_datetime(raw.date, format="mixed").dt.normalize()
    by_variant = raw.groupby(KEY + ["family"], observed=True).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"), n_seed=("seed", "nunique")
    ).reset_index()
    if not (by_variant.n_seed == 5).all():
        raise ValueError("Incomplete seed ensemble")
    ens = by_variant.groupby(KEY, observed=True).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"), n_variant=("family", "nunique")
    ).reset_index()
    if not (ens.n_variant == 4).all():
        raise ValueError("Incomplete four-variant ensemble")
    return ens.drop(columns="n_variant")


def main():
    ctx = _fold_ctx(nested=True)
    ens = load_alarm_ensemble()
    test = ens[ens.split == "test"].copy()
    # Restrict to the primary comparison's point set. The persistence file
    # contains those points; the count and pooled published score are audited.
    baseline = pd.read_csv(RES / "preds_baselines_P1b_realtime.csv", usecols=CELL + ["model"])
    baseline["date"] = pd.to_datetime(baseline.date, format="mixed").dt.normalize()
    baseline = baseline[baseline.model == "persistence"]
    test = test[pd.MultiIndex.from_frame(test[CELL]).isin(pd.MultiIndex.from_frame(baseline[CELL]))]
    if len(test) != 4690:
        raise ValueError(f"Expected 4,690 shared test points, got {len(test)}")
    cal = ens[ens.split == "cal"].copy()

    pooled = fit_threshold(cal, ctx)
    rows = []
    for fold in FOLDS:
        local = fit_threshold(cal[cal.fold == fold], ctx)
        group = test[test.fold == fold]
        thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(group.fold, group.age_group)])
        lab = group.y_true.to_numpy() >= thr
        for rule, mult in (("pooled", pooled), ("fold-local", local)):
            alarm = group.y_pred.to_numpy() >= mult * thr
            rows.append(dict(
                fold=fold, rule=rule, threshold_multiple=mult,
                n=len(group), events=int(lab.sum()), negative_weeks=int((~lab).sum()),
                recall=float((alarm & lab).sum() / lab.sum()),
                far=float((alarm & ~lab).sum() / (~lab).sum()),
            ))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "final_alarm_perfold_1102.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nSeason means:")
    print(out.groupby("rule")[["recall", "far"]].mean().to_string(float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
