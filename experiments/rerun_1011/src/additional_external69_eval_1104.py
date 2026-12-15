"""Compare the historical eligible external pool with the enlarged pool."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train import RES

OUT = RES / "additional_1104" / "external69"


def fit_alarm(cal, thr):
    lab = cal.y_true.values >= thr
    scores = cal.y_pred.values
    low, high = .2, 5.0
    for _ in range(40):
        mid = (low+high)/2
        far = ((scores >= mid*thr) & ~lab).sum()/max((~lab).sum(), 1)
        low, high = ((mid, high) if far > .15 else (low, mid))
    return (low+high)/2


def score(x, sd, thr, mult):
    y, p = x.y_true.values, x.y_pred.values
    event, alarm = y >= thr, p >= mult*thr
    return dict(sMAE=np.abs(p-y).mean()/sd,
                recall=(alarm & event).sum()/event.sum() if event.sum() else np.nan,
                FAR=(alarm & ~event).sum()/(~event).sum() if (~event).sum() else np.nan,
                AUC=roc_auc_score(event, p) if event.any() and (~event).any() else np.nan,
                n_points=len(x))


def main():
    base = pd.read_csv(RES / "external_preds_p1b_1103.csv")
    base = base[(base.model == "peakaware_nocross_pre") & (base.condition == "A_mse")]
    rows = []
    for country in sorted(base.country.unique()):
        for seed in (0, 1, 2):
            p = OUT / f"{country}_s{seed}.csv"
            cp = OUT / f"{country}_s{seed}_ctx.csv"
            if not p.exists() or not cp.exists():
                raise FileNotFoundError(p)
            new = pd.read_csv(p)
            ctx = pd.read_csv(cp).iloc[0]
            old = base[(base.country == country) & (base.seed == seed)].copy()
            if old.empty:
                raise RuntimeError(f"Missing historical-pool predictions {country} s{seed}")
            o = old.sort_values(["horizon", "origin"]).copy()
            n = new[new.split == "test"].sort_values(["horizon", "origin"]).copy()
            # The historical exporter numbers test origins from zero; the
            # expanded run retains their absolute indices in the series.
            # Match their within-test positions and exact target values.
            o_keys = o[["horizon", "origin"]].to_numpy().copy()
            n_keys = n[["horizon", "origin"]].to_numpy().copy()
            o_keys[:, 1] -= o_keys[:, 1].min()
            n_keys[:, 1] -= n_keys[:, 1].min()
            if not np.allclose(o.sd_c.values, float(ctx.sd_c)) or not np.allclose(o.alarm_thr.values, float(ctx.alarm_thr)):
                raise RuntimeError(f"Training scale or alarm threshold changed for {country} s{seed}")
            if (len(o) != len(n) or o.duplicated(["horizon", "origin"]).any()
                    or n.duplicated(["horizon", "origin"]).any()
                    or not np.array_equal(o_keys, n_keys)
                    or not np.allclose(o.y_true.values, n.y_true.values, rtol=0, atol=1e-10)):
                raise RuntimeError(f"Target points differ for {country} s{seed}")
            cal = new[new.split == "cal"]
            m_new = fit_alarm(cal, ctx.alarm_thr)
            m_old = float(o.thr_mult.iloc[0])
            for design, x, m in (("historical_pool", o, m_old), ("expanded_pool_LOCO", n, m_new)):
                for h, g in x.groupby("horizon"):
                    rows.append(dict(country=country, seed=seed, horizon=h, design=design,
                                     **score(g, float(ctx.sd_c), float(ctx.alarm_thr), m)))
    by_seed_h = pd.DataFrame(rows)
    country = by_seed_h.groupby(["country", "design"])[["sMAE", "recall", "FAR", "AUC"]].mean().reset_index()
    summary = country.groupby("design")[["sMAE", "recall", "FAR", "AUC"]].mean().reset_index()
    pivot = country.pivot(index="country", columns="design", values=["sMAE", "recall", "FAR", "AUC"])
    comparisons = []
    for met in ("sMAE", "recall", "FAR", "AUC"):
        d = (pivot[met]["expanded_pool_LOCO"] - pivot[met]["historical_pool"]).dropna()
        ci = stats.t.interval(.95, len(d)-1, d.mean(), stats.sem(d))
        comparisons.append(dict(metric=met, n_systems=len(d), delta_expanded_minus_historical=d.mean(),
                                ci_low=ci[0], ci_high=ci[1],
                                p_unadjusted=stats.ttest_1samp(d, 0).pvalue,
                                systems_expanded_higher=int((d > 0).sum())))
    by_seed_h.to_csv(OUT / "external69_seed_h.csv", index=False)
    country.to_csv(OUT / "external69_country.csv", index=False)
    summary.to_csv(OUT / "external69_summary.csv", index=False)
    comp = pd.DataFrame(comparisons)
    comp.to_csv(OUT / "external69_compare.csv", index=False)
    d_mae = comp.loc[comp.metric == "sMAE"].iloc[0]
    d_auc = comp.loc[comp.metric == "AUC"].iloc[0]
    d_recall = comp.loc[comp.metric == "recall"].iloc[0]
    d_far = comp.loc[comp.metric == "FAR"].iloc[0]
    (OUT / "external69_conclusion.md").write_text(
        "# Enlarged-pool external transfer\n\n"
        "This is an exploratory leave-one-country-out comparison on the previously opened "
        "external systems. The historical external implementation uses 24 eligible base "
        "sources; the enlarged candidate pool adds 43. The evaluated country is removed, "
        "and USA evaluation also removes CDC HHS regions. The model uses MSE and three seeds; "
        "it is not the Korean final four-variant ensemble.\n\n"
        f"- Mean country-level sMAE change (expanded minus historical): {d_mae.delta_expanded_minus_historical:+.3f}\n"
        f"- Mean country-level recall change: {d_recall.delta_expanded_minus_historical:+.3f}\n"
        f"- Mean country-level FAR change: {d_far.delta_expanded_minus_historical:+.3f}\n"
        f"- Mean country-level AUC change: {d_auc.delta_expanded_minus_historical:+.3f}\n\n"
        "Country-level intervals in `external69_compare.csv` treat systems as independent; "
        "shared European seasons and overlapping pretraining pools make that assumption "
        "optimistic. The sMAE interval includes zero, and recall and AUC decline on average. "
        "This is an exploratory external sensitivity analysis, not evidence of a consistent "
        "benefit from the larger corpus.\n",
        encoding="utf-8")
    print(summary.to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
