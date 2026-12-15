"""Exploratory R3 sensitivity on already opened Korean seasons.

Choose one of A1--A4 or their equal ensemble independently in each fold using
that fold's tuning season. Keep the final point objective, architecture, and
five seeds fixed. This does not undo the earlier test-informed choice of the
candidate set or objective, so it is not an independent R3 validation.
Outputs are isolated from manuscript aggregation under results/additional_1104.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
RES = Path(__file__).resolve().parent.parent / "results"

OUT = RES / "additional_1104"
KEY = ["fold", "age_group", "horizon", "date", "split"]
CELL = KEY[:-1]
FOLDS = ("F2", "F3", "F4", "F5")
GRID = np.round(np.arange(0.80, 1.41, 0.02), 2)


def context():
    x = pd.read_csv(RES / "alarm_foldlocal_1103_thresholds.csv")
    return {(r.fold, r.age_group): dict(sd=r.sd, high=r.q75_event_threshold)
            for r in x.itertuples()}


def common_points():
    x = pd.read_csv(RES / "final_interval_1103_points.csv", usecols=CELL + ["model_id", "rule"])
    x = x[(x.model_id == "PP-Former final / point") & (x.rule == "cell")].copy()
    x["date"] = pd.to_datetime(x.date)
    return pd.MultiIndex.from_frame(x[CELL])


def season_scores(te, ctx):
    te = te.copy()
    te["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(te.fold, te.age_group)]
    te["ae_z"] = (te.y_pred - te.y_true).abs() / te.sd
    te["bias_z"] = (te.y_pred - te.y_true) / te.sd
    te["hi"] = [y >= ctx[(f, a)]["high"] for f, a, y in zip(te.fold, te.age_group, te.y_true)]
    rows = []
    for f, g in te.groupby("fold"):
        cell = g.groupby(["age_group", "horizon"]).ae_z.mean()
        rows.append(dict(fold=f, sMAE=cell.mean(), MAE=(g.y_pred-g.y_true).abs().mean(),
                         high_sMAE=g.loc[g.hi, "ae_z"].mean(), high_bias_z=g.loc[g.hi, "bias_z"].mean()))
    return pd.DataFrame(rows).set_index("fold")


def load_candidates():
    parts = []
    for arm in range(1, 5):
        for suffix in ("hb", "hb34"):
            path = RES / f"preds_losszoo_P1b_realtime_s2_cj_A{arm}_{suffix}.csv"
            x = pd.read_csv(path, usecols=KEY + ["condition", "seed", "y_true", "y_pred"])
            x = x[x.condition.eq("C_pinball75")].copy()
            x["candidate"] = f"A{arm}"
            parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    x["date"] = pd.to_datetime(x.date)
    n = x.groupby(KEY + ["candidate"]).seed.nunique()
    if not n.eq(5).all():
        raise RuntimeError(f"Five-seed prediction cells incomplete: {(~n.eq(5)).sum()}")
    v = x.groupby(KEY + ["candidate"], as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    e = v.groupby(KEY, as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
        n=("candidate", "nunique"))
    if not e.n.eq(4).all():
        raise RuntimeError("Four-arm ensemble cells incomplete")
    return pd.concat([v, e.drop(columns="n").assign(candidate="E4")], ignore_index=True)


def fold_smae(x, ctx):
    x = x.copy()
    x["ae_z"] = (x.y_pred - x.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(x.fold, x.age_group)]
    return x.groupby(["fold", "candidate", "age_group", "horizon"], observed=True).ae_z.mean().groupby(
        ["fold", "candidate"], observed=True).mean().rename("sMAE").reset_index()


def calibrate_selected(v, winners, ctx):
    selected = pd.concat([v[(v.fold == f) & (v.candidate == c)]
                          for f, c in winners.items()], ignore_index=True)
    cal = selected[selected.split == "cal"].copy()
    cal["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(cal.fold, cal.age_group)]
    rows = []
    for (f, h), g in cal.groupby(["fold", "horizon"]):
        score = [((k * g.y_pred - g.y_true).abs() / g.sd).groupby(g.age_group).mean().mean() for k in GRID]
        rows.append(dict(fold=f, horizon=h, k=float(GRID[int(np.argmin(score))])))
    k = pd.DataFrame(rows)
    z = selected.merge(k, on=["fold", "horizon"], validate="many_to_one")
    z["y_pred"] *= z.k
    return z, k


def main():
    OUT.mkdir(exist_ok=True)
    ctx = context()
    keep = common_points()
    v = load_candidates()
    tune = fold_smae(v[v.split == "val"], ctx)
    winners = (tune.sort_values(["fold", "sMAE", "candidate"])
               .drop_duplicates("fold").set_index("fold").candidate.to_dict())
    fixed = {f: "E4" for f in FOLDS}
    rows, multipliers = [], []
    for rule, choice in (("fold_selected", winners), ("fixed_E4", fixed)):
        z, k = calibrate_selected(v, choice, ctx)
        k["rule"] = rule
        multipliers.append(k)
        te = z[z.split == "test"].copy()
        te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
        s = season_scores(te, ctx).reset_index()
        s["rule"] = rule
        s["candidate"] = s.fold.map(choice)
        s["n_points"] = len(te)
        rows.append(s)
    season = pd.concat(rows, ignore_index=True)
    pivot = season.pivot(index="fold", columns="rule", values="sMAE")
    delta = pivot.fold_selected - pivot.fixed_E4
    ci = stats.t.interval(0.95, len(delta)-1, delta.mean(), stats.sem(delta))
    summary = pd.DataFrame([dict(
        fixed_sMAE=pivot.fixed_E4.mean(), selected_sMAE=pivot.fold_selected.mean(),
        delta_selected_minus_fixed=delta.mean(), ci_low=ci[0], ci_high=ci[1],
        p_unadjusted=stats.ttest_1samp(delta, 0).pvalue,
        selected_better_seasons=int((delta < 0).sum()), n_seasons=len(delta),
        common_test_points=int(season.n_points.iloc[0]))])
    tune.to_csv(OUT / "r3_tuning_candidates.csv", index=False)
    pd.concat(multipliers).to_csv(OUT / "r3_calibration_multipliers.csv", index=False)
    season.to_csv(OUT / "r3_season.csv", index=False)
    summary.to_csv(OUT / "r3_summary.csv", index=False)
    print("winners", winners)
    print(season.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
