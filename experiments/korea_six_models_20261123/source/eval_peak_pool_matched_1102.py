"""Compare the 26-system baseline, true no-peak control and recent/diverse candidate.

All arms use A_mse, the same folds and seeds 0--2. Evaluation is developmental:
the test seasons were examined before these new configurations were designed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import _fold_ctx


RES = Path(__file__).resolve().parent.parent / "results"
CELL = ["fold", "age_group", "horizon", "target_idx", "split"]
SEEDS = {0, 1, 2}
ARMS = ("d3_nocross", "d3_nocross_nopeak", "d3_nocross_recentdiverse")


def load_arm(arm):
    if arm == "d3_nocross":
        paths = [p for p in RES.glob("preds_losszoo_P1b_realtime_s2_d3_nocross*.csv")
                 if p.stem.split("s2_d3_nocross", 1)[1] in ("", "_b", "_s34a", "_s34b")]
    else:
        paths = sorted((RES / "peak_pool_retrain_1102").glob(f"{arm}__A_mse__F*__s*.csv"))
    if not paths:
        raise ValueError(f"No predictions for {arm}")
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    data = data[(data.condition == "A_mse") & data.seed.isin(SEEDS) & data.split.isin(["val", "test"])]
    if data.duplicated(CELL + ["seed"]).any():
        raise ValueError(f"Duplicate prediction cells in {arm}")
    expected = {(f"F{i}", s) for i in range(2, 6) for s in SEEDS}
    actual = set(zip(data.fold, data.seed))
    if actual != expected:
        raise ValueError(f"Incomplete {arm}; missing {sorted(expected - actual)}")
    ens = data.groupby(CELL, as_index=False).agg(y_true=("y_true", "first"),
                                                  y_pred=("y_pred", "mean"), n_seed=("seed", "nunique"))
    if not (ens.n_seed == len(SEEDS)).all():
        raise ValueError(f"Incomplete seeds in {arm}")
    return ens.drop(columns="n_seed")


def main():
    ctx = _fold_ctx(nested=True)
    predictions = {arm: load_arm(arm) for arm in ARMS}
    ref = predictions[ARMS[0]].rename(columns={"y_pred": ARMS[0]})
    for arm in ARMS[1:]:
        other = predictions[arm].rename(columns={"y_true": f"truth_{arm}", "y_pred": arm})
        ref = ref.merge(other, on=CELL, how="inner", validate="one_to_one")
        if not np.allclose(ref.y_true, ref[f"truth_{arm}"]):
            raise ValueError(f"Mismatched targets for {arm}")
    baseline = pd.read_csv(RES / "preds_baselines_P1b_realtime.csv",
                           usecols=["model", "fold", "age_group", "horizon", "target_idx", "split"])
    baseline = baseline[(baseline.model == "persistence") & (baseline.split == "test")]
    key = ["fold", "age_group", "horizon", "target_idx"]
    keep = pd.MultiIndex.from_frame(baseline[key])
    test_mask = (ref.split != "test") | pd.MultiIndex.from_frame(ref[key]).isin(keep)
    ref = ref[test_mask].copy()
    if len(ref[ref.split == "test"]) != 4690:
        raise ValueError(f"Expected 4,690 shared test points, got {len(ref[ref.split == 'test'])}")
    ref["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(ref.fold, ref.age_group)]
    ref["high"] = [ctx[(f, a)]["high"] for f, a in zip(ref.fold, ref.age_group)]
    rows = []
    for arm in ARMS:
        for (split, fold), group in ref.groupby(["split", "fold"]):
            g = group.copy()
            g["ae_z"] = (g[arm] - g.y_true).abs() / g.sd
            cells = []
            for _, c in g.groupby(["age_group", "horizon"]):
                c = c.sort_values("target_idx")
                high = c.y_true >= c.high
                ypeak = max(c.y_true.max(), 1e-8)
                cells.append(dict(
                    cell_smae=c.ae_z.mean(),
                    high_smae=c.loc[high, "ae_z"].mean() if high.any() else np.nan,
                    peak_amp_error=abs(c[arm].max() - c.y_true.max()) / ypeak,
                    peak_timing_error=abs(int(c.loc[c[arm].idxmax(), "target_idx"]) -
                                          int(c.loc[c.y_true.idxmax(), "target_idx"])),
                ))
            r = pd.DataFrame(cells).mean().to_dict()
            rows.append(dict(arm=arm, split=split, fold=fold, n=len(g),
                             pooled_smae=g.ae_z.mean(), **r))
    out = pd.DataFrame(rows)
    path = RES / "peak_pool_matched_1102_seasons.csv"
    out.to_csv(path, index=False)
    print(out.groupby(["split", "arm"])[["pooled_smae", "cell_smae", "high_smae",
                                        "peak_amp_error", "peak_timing_error"]].mean().round(4))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
