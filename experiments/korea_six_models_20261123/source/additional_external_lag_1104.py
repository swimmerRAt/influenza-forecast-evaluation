"""Hypothetical 1/2/3-week ILI publication-lag sensitivity on external systems.

Use the same no-learning persistence rule and the identical target points for
all lag scenarios. These are assumed lags, not verified historical vintages.
"""
import os
os.environ["EXT_DR_LAG"] = "1"
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from external_val import country_frames, build, windows
from train import RES

OUT = RES / "additional_1104"


def main():
    OUT.mkdir(exist_ok=True)
    ep = pd.read_csv(RES / "external_preds_p1b_1103.csv", usecols=["country", "sd_c"])
    scales = ep.groupby("country").sd_c.first().to_dict()
    frames = country_frames()
    rows = []
    for country in sorted(scales):
        g, seasons = frames[country]
        X, y, ok, ss = build(g)
        w = windows(X, y, ok, ss, {seasons[-1]}, maxlag=3)
        if w is None:
            continue
        origins = w[0]
        for o in origins:
            for h in range(1, 5):
                target = o+h
                if not (ok[target] and all(ok[o-ell] for ell in (1, 2, 3))):
                    continue
                for ell in (1, 2, 3):
                    rows.append(dict(country=country, test_season=seasons[-1],
                                     target_date=g.date.iloc[target], horizon=h, origin=int(o),
                                     lag_weeks=ell, y_true=y[target], y_pred=y[o-ell],
                                     ae_z=abs(y[target]-y[o-ell])/scales[country]))
    point = pd.DataFrame(rows)
    n = point.groupby(["country", "target_date", "horizon"]).lag_weeks.nunique()
    if not n.eq(3).all():
        raise RuntimeError("Lag scenarios have unequal target points")
    country = point.groupby(["country", "lag_weeks"]).agg(
        sMAE=("ae_z", "mean"), n_points=("ae_z", "size")).reset_index()
    piv = country.pivot(index="country", columns="lag_weeks", values="sMAE")
    summary = []
    for ell in (2, 3):
        d = piv[ell] - piv[1]
        ci = stats.t.interval(.95, len(d)-1, d.mean(), stats.sem(d))
        summary.append(dict(lag_weeks=ell, n_systems=len(d),
                            mean_sMAE=piv[ell].mean(), baseline_lag1=piv[1].mean(),
                            delta_vs_lag1=d.mean(), ci_low=ci[0], ci_high=ci[1],
                            p_unadjusted=stats.ttest_1samp(d, 0).pvalue,
                            systems_worse=int((d > 0).sum())))
    point.to_csv(OUT / "external_lag_points.csv", index=False)
    country.to_csv(OUT / "external_lag_country.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "external_lag_summary.csv", index=False)
    print("systems", len(piv), "shared points", len(point)//3)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
