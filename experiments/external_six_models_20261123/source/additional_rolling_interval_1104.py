"""Exploratory online residual recalibration on already opened Korean seasons.

For a forecast targeting week D at horizon h, test residuals enter calibration
only when their target week is <= D - (h+1) weeks. This enforces the one-week
publication lag. Compare a fixed calibration season, expanding history, and
the most recent 32 available residuals. Outputs stay outside manuscript jobs.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from additional_r3_1104 import RES, context, common_points, load_candidates, calibrate_selected, FOLDS

OUT = RES / "additional_1104"
LEVELS = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98])
ALPHAS = 1 - LEVELS
KEY = ["fold", "age_group", "horizon", "date"]


def halfwidths(residuals):
    r = np.sort(np.asarray(residuals, float))
    k = np.ceil((len(r) + 1) * LEVELS).astype(int)
    return r[np.clip(k, 1, len(r)) - 1]


def evaluate(y, pred, q, sd):
    lo, hi = pred - q, pred + q
    interval_score = (hi - lo) + 2 / ALPHAS * (lo - y) * (y < lo) + 2 / ALPHAS * (y - hi) * (y > hi)
    wis = (0.5 * abs(y-pred) + np.sum(ALPHAS / 2 * interval_score)) / (len(LEVELS) + .5)
    return dict(wis_z=wis/sd, cov80=float(lo[7] <= y <= hi[7]), cov95=float(lo[9] <= y <= hi[9]),
                wid80_z=2*q[7]/sd, wid95_z=2*q[9]/sd)


def main():
    OUT.mkdir(exist_ok=True)
    ctx = context()
    v = load_candidates()
    z, _ = calibrate_selected(v, {f: "E4" for f in FOLDS}, ctx)
    z = z[z.split.isin(["cal", "test"])].copy()
    keep = common_points()
    te = z[z.split == "test"]
    z = pd.concat([z[z.split == "cal"], te[pd.MultiIndex.from_frame(te[KEY]).isin(keep)]], ignore_index=True)
    rows = []
    for (f, a, h), g in z.groupby(["fold", "age_group", "horizon"]):
        cal = g[g.split == "cal"].sort_values("date")
        test = g[g.split == "test"].sort_values("date")
        initial = list(zip(cal.date.tolist(), (cal.y_true-cal.y_pred).abs().tolist()))
        history = initial.copy()
        sd, high = ctx[(f, a)]["sd"], ctx[(f, a)]["high"]
        for r in test.itertuples():
            cutoff = r.date - pd.Timedelta(weeks=int(h)+1)
            available = [err for date, err in history if date <= cutoff]
            fixed = [err for _, err in initial]
            pools = {"fixed_cal": fixed, "expanding": available, "rolling32": available[-32:]}
            for rule, residuals in pools.items():
                if len(residuals) < 5:
                    raise RuntimeError(f"Too few published residuals: {f}, {a}, {h}, {r.date}, {rule}")
                q = halfwidths(residuals)
                rows.append(dict(rule=rule, fold=f, age_group=a, horizon=h, date=r.date,
                                 peak=int(r.y_true >= high), n_residuals=len(residuals),
                                 **evaluate(r.y_true, r.y_pred, q, sd)))
            history.append((r.date, abs(r.y_true-r.y_pred)))
    point = pd.DataFrame(rows)
    # Compare the fixed arm to the manuscript's existing point-level output.
    ref = pd.read_csv(RES / "final_interval_1103_points.csv")
    ref = ref[(ref.rule == "cell") & (ref.model_id == "PP-Former final / point")].copy()
    ref.date = pd.to_datetime(ref.date)
    fixed = point[point.rule == "fixed_cal"].merge(ref, on=KEY, suffixes=("", "_ref"), validate="one_to_one")
    if len(fixed) != len(ref):
        raise RuntimeError("Fixed-calibration points do not match the original evaluation")
    for metric in ("wis_z", "cov80", "cov95", "wid80_z", "wid95_z"):
        if np.max(np.abs(fixed[metric] - fixed[f"{metric}_ref"])) > 1e-8:
            raise RuntimeError(f"Original interval reproduction failed for {metric}")
    mets = ["wis_z", "cov80", "cov95", "wid80_z", "wid95_z"]
    season = point.groupby(["rule", "fold"])[mets].mean().reset_index()
    season_peak = point.groupby(["rule", "fold", "peak"])[mets].mean().reset_index()
    summary = season.groupby("rule")[mets].mean().reset_index()
    fixed_s = season[season.rule == "fixed_cal"].set_index("fold")
    comparisons = []
    for rule in ("expanding", "rolling32"):
        other = season[season.rule == rule].set_index("fold")
        for met in mets:
            d = other[met] - fixed_s[met]
            ci = stats.t.interval(.95, 3, d.mean(), stats.sem(d))
            comparisons.append(dict(rule=rule, metric=met, delta_vs_fixed=d.mean(),
                                    ci_low=ci[0], ci_high=ci[1], p_unadjusted=stats.ttest_1samp(d, 0).pvalue))
    point.to_csv(OUT / "rolling_interval_points.csv", index=False)
    season.to_csv(OUT / "rolling_interval_season.csv", index=False)
    season_peak.to_csv(OUT / "rolling_interval_peak.csv", index=False)
    summary.to_csv(OUT / "rolling_interval_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "rolling_interval_comparison.csv", index=False)
    print("Reproduced original fixed intervals on", len(fixed), "points")
    print(summary.to_string(index=False))
    print(season.to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
