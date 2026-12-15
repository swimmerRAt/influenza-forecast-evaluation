"""Aggregate the matched 69-system no-anchor ablation after all 20 runs finish."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from additional_r3_1104 import (RES, context, common_points, load_candidates,
                                calibrate_selected, season_scores, FOLDS, KEY, CELL)

OUT = RES / "additional_1104"


def load_noanchor():
    parts = []
    for arm in range(1, 5):
        for seed in range(5):
            p = OUT / "noanchor" / f"noanchor_A{arm}_s{seed}.csv"
            if not p.exists():
                raise FileNotFoundError(p)
            x = pd.read_csv(p, usecols=KEY + ["seed", "y_true", "y_pred"])
            if set(x.seed) != {seed}:
                raise ValueError(f"Unexpected seed in {p}")
            x["candidate"] = f"A{arm}"
            parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    x.date = pd.to_datetime(x.date)
    n = x.groupby(KEY + ["candidate"]).seed.nunique()
    if not n.eq(5).all():
        raise RuntimeError(f"Missing seed cells: {(~n.eq(5)).sum()}")
    v = x.groupby(KEY + ["candidate"], as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    e = v.groupby(KEY, as_index=False).agg(y_true=("y_true", "first"),
                                          y_pred=("y_pred", "mean"), n=("candidate", "nunique"))
    if not e.n.eq(4).all():
        raise RuntimeError("Four-arm cells incomplete")
    return e.drop(columns="n").assign(candidate="E4")


def main():
    ctx, keep = context(), common_points()
    arms = {"anchored_final": load_candidates(), "no_anchor": load_noanchor()}
    anchored = arms["anchored_final"].query("candidate == 'E4'")
    no_anchor = arms["no_anchor"]
    paired = anchored.merge(no_anchor, on=KEY, how="outer", validate="one_to_one",
                            indicator=True, suffixes=("_anchored", "_noanchor"))
    if len(paired) != len(anchored) or len(paired) != len(no_anchor) or not paired["_merge"].eq("both").all():
        raise RuntimeError("Anchor and no-anchor predictions do not cover the same cells")
    if not np.allclose(paired.y_true_anchored, paired.y_true_noanchor, rtol=0, atol=1e-10):
        raise RuntimeError("Anchor and no-anchor predictions have different targets")
    rows, krows = [], []
    for name, v in arms.items():
        z, k = calibrate_selected(v, {f: "E4" for f in FOLDS}, ctx)
        k["model"] = name
        krows.append(k)
        te = z[z.split == "test"].copy()
        te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
        s = season_scores(te, ctx).reset_index()
        s["model"] = name
        s["n_points"] = len(te)
        rows.append(s)
    season = pd.concat(rows, ignore_index=True)
    if not season.n_points.eq(4690).all():
        raise RuntimeError("Common-point count changed")
    pivot = season.pivot(index="fold", columns="model", values="sMAE")
    d = pivot.no_anchor - pivot.anchored_final
    ci = stats.t.interval(.95, 3, d.mean(), stats.sem(d))
    summ = pd.DataFrame([dict(
        anchored_sMAE=pivot.anchored_final.mean(), noanchor_sMAE=pivot.no_anchor.mean(),
        delta_noanchor_minus_anchor=d.mean(), ci_low=ci[0], ci_high=ci[1],
        p_unadjusted=stats.ttest_1samp(d, 0).pvalue,
        noanchor_worse_seasons=int((d > 0).sum()), n_seasons=4)])
    season.to_csv(OUT / "noanchor_season.csv", index=False)
    pd.concat(krows).to_csv(OUT / "noanchor_calibration_multipliers.csv", index=False)
    summ.to_csv(OUT / "noanchor_summary.csv", index=False)
    verdict = ("Four-season paired interval excludes zero in favor of anchoring; this is a candidate "
               "retrospective model-component result, not independent validation."
               if ci[0] > 0 else
               "The four-season paired interval includes zero; the ablation "
               "does not establish an anchor benefit at the final data scale.")
    (OUT / "noanchor_conclusion.md").write_text(
        "# Matched final-scale anchor ablation\n\n"
        "This experiment used the already opened Korean development seasons, 4 data arms × "
        "5 seeds, pinball-0.75 point objective, and 4,690 shared test points. The architecture "
        "and calibration grid were held fixed. The target was changed to absolute ILI; "
        "the existing Scaler also uses absolute-target statistics to normalize ILI inputs "
        "in this arm. This is a target-formulation comparison, not a pure architectural "
        "intervention.\n\n"
        f"- Anchored sMAE: {pivot.anchored_final.mean():.3f}\n"
        f"- No-anchor sMAE: {pivot.no_anchor.mean():.3f}\n"
        f"- Difference (no-anchor minus anchored): {d.mean():+.3f} "
        f"[95% season-paired interval {ci[0]:+.3f}, {ci[1]:+.3f}]\n"
        f"- No-anchor worse seasons: {int((d > 0).sum())}/4\n\n"
        f"{verdict}\n", encoding="utf-8")
    print(season.to_string(index=False))
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
