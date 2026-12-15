"""Retrospective fold-local choice among 4 data arms x 3 existing objectives.

Five-seed forecasts are read from existing development runs. Each fold uses
only its own tuning season to choose one arm/objective or its four-arm mean,
then its own calibration season for the multiplier. Candidate definitions
were previously informed by opened test seasons; this is sensitivity only.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from additional_r3_1104 import (RES, OUT, KEY, CELL, FOLDS, context,
                                common_points, fold_smae, calibrate_selected, season_scores)

FILES = {"A_mse": ("", "_s34a"),
         "C_pinball75": ("_hb", "_hb34"),
         "weight_hi_L0.4": ("_hb", "_hb34")}


def load_all():
    parts = []
    for arm in range(1, 5):
        for objective, suffixes in FILES.items():
            for suffix in suffixes:
                path = RES / f"preds_losszoo_P1b_realtime_s2_cj_A{arm}{suffix}.csv"
                x = pd.read_csv(path, usecols=KEY + ["condition", "seed", "y_true", "y_pred"])
                x = x[x.condition.eq(objective)].copy()
                x["candidate"] = f"{objective}__A{arm}"
                parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    x.date = pd.to_datetime(x.date)
    n = x.groupby(KEY + ["candidate"]).seed.nunique()
    if not n.eq(5).all():
        raise RuntimeError(f"Incomplete five-seed cells: {(~n.eq(5)).sum()}")
    v = x.groupby(KEY + ["candidate"], as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    ensembles = []
    for obj in FILES:
        g = v[v.candidate.str.startswith(obj + "__")]
        e = g.groupby(KEY, as_index=False).agg(y_true=("y_true", "first"),
                                               y_pred=("y_pred", "mean"), n=("candidate", "nunique"))
        if not e.n.eq(4).all():
            raise RuntimeError(f"Four-arm ensemble incomplete for {obj}")
        ensembles.append(e.drop(columns="n").assign(candidate=f"{obj}__E4"))
    return pd.concat([v] + ensembles, ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    ctx, keep = context(), common_points()
    v = load_all()
    tune = fold_smae(v[v.split == "val"], ctx)
    winners = tune.sort_values(["fold", "sMAE", "candidate"]).drop_duplicates("fold").set_index("fold").candidate.to_dict()
    final = {f: "C_pinball75__E4" for f in FOLDS}
    rows, krows = [], []
    for rule, choice in (("fold_selected_15", winners), ("final_fixed", final)):
        z, k = calibrate_selected(v, choice, ctx)
        k["rule"] = rule
        krows.append(k)
        te = z[z.split == "test"]
        te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
        s = season_scores(te, ctx).reset_index()
        s["rule"] = rule
        s["candidate"] = s.fold.map(choice)
        s["n_points"] = len(te)
        rows.append(s)
    season = pd.concat(rows, ignore_index=True)
    piv = season.pivot(index="fold", columns="rule", values="sMAE")
    d = piv.fold_selected_15 - piv.final_fixed
    ci = stats.t.interval(.95, 3, d.mean(), stats.sem(d))
    summary = pd.DataFrame([dict(final_sMAE=piv.final_fixed.mean(), selected_sMAE=piv.fold_selected_15.mean(),
                                 delta_selected_minus_final=d.mean(), ci_low=ci[0], ci_high=ci[1],
                                 p_unadjusted=stats.ttest_1samp(d, 0).pvalue,
                                 selected_better_seasons=int((d < 0).sum()), n_seasons=4)])
    tune.to_csv(OUT / "r3_fullchoice_tuning.csv", index=False)
    pd.concat(krows).to_csv(OUT / "r3_fullchoice_multipliers.csv", index=False)
    season.to_csv(OUT / "r3_fullchoice_season.csv", index=False)
    summary.to_csv(OUT / "r3_fullchoice_summary.csv", index=False)
    print("winners", winners)
    print(season.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
