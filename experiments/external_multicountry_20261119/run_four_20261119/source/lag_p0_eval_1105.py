"""Paired P0/P1b publication-lag comparison for four retrained models.

Usage: python lag_p0_eval_1105.py
Requires every P0 run from lag_p0_train_1105.py to be complete. Scores each
protocol only on identical test cells and fits PP-Former point multipliers on
that protocol's own calibration season. Results are retrospective sensitivity
analysis, not an independent test of the final PP-Former.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import eval_ext as E
import loss_zoo as LZ
from dataset import PANEL
from splits import make_folds
from train import RES


KEY = ["fold", "age_group", "horizon", "date"]
PKEY = KEY + ["split"]
USE = PKEY + ["family", "condition", "seed", "y_true", "y_pred", "protocol"]
FOLDS = ("F2", "F3", "F4", "F5")
PROTOS = ("P0_hindcast", "P1b_realtime")
MODELS = ("PatchTST", "Cola-GNN", "PP-Former")
GRID = np.round(np.arange(0.80, 1.41, 0.02), 2)
OUT = RES / "lag_p0_1105"


def files(model, proto):
    p0 = proto == PROTOS[0]
    if model == "PatchTST":
        return (sorted(RES.glob("preds_losszoo_P0_hindcast_lag1105_patch_*.csv")) if p0 else
                [RES / "preds_losszoo_P1b_realtime_tst.csv",
                 RES / "preds_losszoo_P1b_realtime_s34_patchtst_vanilla_p1b.csv"])
    if model == "Cola-GNN":
        return [RES / f"preds_losszoo_{proto}_colagnn.csv"]
    if model == "PP-Former":
        return (sorted(RES.glob("preds_losszoo_P0_hindcast_s2_cj_A?_lag1105_s?.csv")) if p0 else
                [RES / f"preds_losszoo_P1b_realtime_s2_cj_A{i}_{suffix}.csv"
                 for i in range(1, 5) for suffix in ("hb", "hb34")])
    raise ValueError(model)


def raw(model, proto):
    paths = files(model, proto)
    if not paths or any(not p.exists() for p in paths):
        raise RuntimeError(f"missing {model} {proto} prediction files")
    chunks = []
    for path in paths:
        d = pd.read_csv(path, usecols=USE)
        if model == "PatchTST":
            d = d[d.family.eq("patchtst_vanilla")]
        elif model == "Cola-GNN":
            d = d[d.family.eq("colagnn")]
        else:
            d = d[d.family.isin([f"peakaware_cj_A{i}" for i in range(1, 5)]) &
                  d.condition.eq("C_pinball75")]
        if len(d):
            chunks.append(d)
    if not chunks:
        raise RuntimeError(f"empty {model} {proto} predictions")
    d = pd.concat(chunks, ignore_index=True)
    if set(d.protocol) != {proto}:
        raise RuntimeError(f"protocol mismatch: {model} {proto}")
    d["date"] = pd.to_datetime(d.date, format="mixed").dt.normalize()
    if model == "PP-Former":
        d["condition"] = d.family
    needed = ({"PatchTST": list(dict(LZ.conditions())),
               "Cola-GNN": ["A_mse"],
               "PP-Former": [f"peakaware_cj_A{i}" for i in range(1, 5)]}[model])
    nseed = 3 if model == "Cola-GNN" else 5
    for condition in needed:
        x = d[d.condition.eq(condition)]
        if set(x.seed) != set(range(nseed)) or set(x[x.split.eq("test")].fold) != set(FOLDS):
            raise RuntimeError(f"incomplete {model} {proto} {condition}: "
                               f"seeds={sorted(x.seed.unique())}, test folds={sorted(x[x.split.eq('test')].fold.unique())}")
    d = d[d.condition.isin(needed)]
    dup = d.duplicated(PKEY + ["condition", "seed"])
    if dup.any():
        raise RuntimeError(f"duplicate predictions: {model} {proto} ({dup.sum()})")
    return d


def ensemble(d, nseed):
    g = d.groupby(PKEY + ["condition"], observed=True).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
        n=("seed", "nunique"), y_min=("y_true", "min"), y_max=("y_true", "max")).reset_index()
    if (g.n != nseed).any() or ((g.y_max - g.y_min).abs() > 1e-5).any():
        raise RuntimeError("seed coverage or targets differ in ensemble")
    return g.drop(columns=["n", "y_min", "y_max"])


def select_by_validation(model, proto, g, ctx):
    v = g[g.split.eq("val")].copy()
    v["ae_z"] = np.abs(v.y_pred - v.y_true) / [ctx[(f, a)]["sd"] for f, a in zip(v.fold, v.age_group)]
    s = v.groupby(["fold", "condition"]).ae_z.mean().reset_index()
    s["model"], s["protocol"] = model, proto
    pick = s.sort_values(["fold", "ae_z", "condition"]).groupby("fold").head(1)
    if set(pick.fold) != set(FOLDS):
        raise RuntimeError(f"missing validation selection: {model} {proto}")
    e = g.merge(pick[["fold", "condition"]], on=["fold", "condition"])
    return e.drop(columns="condition"), pick


def calibrate_pp(g, proto, ctx):
    if set(g.condition) != {f"peakaware_cj_A{i}" for i in range(1, 5)}:
        raise RuntimeError(f"incomplete PP ensemble: {proto}")
    e = g.groupby(PKEY, observed=True).agg(y_true=("y_true", "first"),
                                           y_pred=("y_pred", "mean"),
                                           n=("condition", "nunique"),
                                           y_min=("y_true", "min"),
                                           y_max=("y_true", "max")).reset_index()
    if (e.n != 4).any() or ((e.y_max - e.y_min).abs() > 1e-5).any():
        raise RuntimeError(f"PP arm coverage or targets differ: {proto}")
    e = e.drop(columns=["n", "y_min", "y_max"])
    cal = e[e.split.eq("cal")].copy()
    cal["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(cal.fold, cal.age_group)]
    factors = []
    for fold in FOLDS:
        for h in range(1, 5):
            x = cal[cal.fold.eq(fold) & cal.horizon.eq(h)]
            if x.empty:
                raise RuntimeError(f"empty PP calibration: {proto} {fold} h{h}")
            errs = []
            for k in GRID:
                z = x.assign(ae=np.abs(k * x.y_pred - x.y_true) / x.sd)
                errs.append(z.groupby("age_group").ae.mean().mean())
            factors.append(dict(model="PP-Former", protocol=proto, fold=fold,
                                horizon=h, multiplier=float(GRID[np.argmin(errs)])))
    kmap = {(x["fold"], x["horizon"]): x["multiplier"] for x in factors}
    e["y_pred"] *= [kmap[(f, h)] for f, h in zip(e.fold, e.horizon)]
    return e, factors


def model_predictions(model, proto, ctx):
    d = raw(model, proto)
    g = ensemble(d, 3 if model == "Cola-GNN" else 5)
    pick, factors = [], []
    if model == "PatchTST":
        e, s = select_by_validation(model, proto, g, ctx)
        pick = s.to_dict("records")
    elif model == "PP-Former":
        e, factors = calibrate_pp(g, proto, ctx)
    else:
        e = g.drop(columns="condition")
    te = e[e.split.eq("test")].copy()
    if set(te.fold) != set(FOLDS):
        raise RuntimeError(f"missing test fold: {model} {proto}")
    if te.duplicated(KEY).any():
        raise RuntimeError(f"duplicate test cells: {model} {proto}")
    return te, pick, factors


def season_scores(d, ctx):
    z = d.copy()
    z["ae_z"] = np.abs(z.y_pred - z.y_true) / [ctx[(f, a)]["sd"] for f, a in zip(z.fold, z.age_group)]
    return z.groupby(["fold", "age_group", "horizon"]).ae_z.mean().groupby("fold").mean()


def available_targets():
    panel = pd.read_csv(PANEL, usecols=["season", "observed", "covid_masked", "ili"])
    return sum(
        len(panel[panel.season.eq(f.test_season) & panel.observed &
                  ~panel.covid_masked & panel.ili.notna()]) * 4
        for f in make_folds(nested=True) if f.fold_id in FOLDS
    )


def comparison(model, a, b, ctx, scope, denominator):
    x = a.merge(b, on=KEY, suffixes=("_P0", "_P1b"), validate="one_to_one")
    if ((x.y_true_P0 - x.y_true_P1b).abs() > 1e-5).any():
        raise RuntimeError(f"target mismatch: {model} {scope}")
    if set(x.fold) != set(FOLDS):
        raise RuntimeError(f"missing paired fold: {model} {scope}")
    p0 = x[KEY + ["y_true_P0", "y_pred_P0"]].rename(columns={"y_true_P0": "y_true", "y_pred_P0": "y_pred"})
    p1 = x[KEY + ["y_true_P1b", "y_pred_P1b"]].rename(columns={"y_true_P1b": "y_true", "y_pred_P1b": "y_pred"})
    s0, s1 = season_scores(p0, ctx), season_scores(p1, ctx)
    delta = s1 - s0
    ci = stats.t.interval(0.95, 3, loc=delta.mean(), scale=stats.sem(delta))
    summary = dict(model=model, scope=scope, p0_smae=float(s0.mean()),
                   p1b_smae=float(s1.mean()), delay_delta=float(delta.mean()),
                   ci95_lo=float(ci[0]), ci95_hi=float(ci[1]),
                   seasons_delay_worse=int((delta > 0).sum()), n_shared=len(x),
                   n_p0=len(a), n_p1b=len(b),
                   coverage_p0=len(a) / denominator, coverage_p1b=len(b) / denominator)
    season = [dict(model=model, scope=scope, fold=f, p0_smae=float(s0[f]),
                   p1b_smae=float(s1[f]), delay_delta=float(delta[f]),
                   n_shared=int((x.fold == f).sum())) for f in FOLDS]
    return summary, season


def main():
    ctx = E._fold_ctx()
    preds, selections, factors = {}, [], []
    for model in MODELS:
        for proto in PROTOS:
            te, pick, cal = model_predictions(model, proto, ctx)
            preds[(model, proto)] = te
            selections += pick
            factors += cal
            print(model, proto, len(te), flush=True)
    common = None
    for te in preds.values():
        cells = set(map(tuple, te[KEY].itertuples(index=False, name=None)))
        common = cells if common is None else common & cells
    if not common:
        raise RuntimeError("no four-model shared test cells")
    summaries, seasons = [], []
    denominator = available_targets()
    for model in MODELS:
        a, b = (preds[(model, p)] for p in PROTOS)
        for scope, x, y in (("paired_model", a, b),
                            ("shared_all_four", a[pd.MultiIndex.from_frame(a[KEY]).isin(common)],
                             b[pd.MultiIndex.from_frame(b[KEY]).isin(common)])):
            r, s = comparison(model, x, y, ctx, scope, denominator)
            summaries.append(r)
            seasons += s
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(seasons).to_csv(OUT / "season.csv", index=False)
    pd.DataFrame(selections).to_csv(OUT / "validation_selection.csv", index=False)
    pd.DataFrame(factors).to_csv(OUT / "pp_calibration.csv", index=False)
    print(pd.DataFrame(summaries).round(3).to_string(index=False))
    print("four-model shared cells:", len(common), "/ available targets:", denominator)


if __name__ == "__main__":
    main()
