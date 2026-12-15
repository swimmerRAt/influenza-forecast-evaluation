"""Evaluate the matched 2x2 peak-path ablation and phase-aware candidate."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eval_peak_pool_candidates_1103 import load, score, secondary


ARMS = ("original", "nopeak", "poolonly", "residualonly", "phasepeak")
RES = Path(__file__).resolve().parent.parent / "results"


def main():
    frame = load(ARMS)  # checks all seeds, points, and targets before scoring
    season = score(frame)
    secondary_season = secondary(frame)
    season.to_csv(RES / "peak_pool_phase_seasons_1103.csv", index=False)
    secondary_season.to_csv(RES / "peak_pool_phase_secondary_1103.csv", index=False)

    wide = season.pivot(index=["split", "fold"], columns="arm", values="ae_z")
    val, test = wide.loc["val"], wide.loc["test"]
    print("Tuning-season sMAE:")
    print(val.round(5).to_string())
    print("\nTest-season sMAE:")
    print(test.round(5).to_string())

    rows = []
    for arm in ARMS:
        diff = (test[arm] - test.nopeak).to_numpy()
        sd = diff.std(ddof=1)
        margin = stats.t.ppf(0.975, len(diff) - 1) * sd / np.sqrt(len(diff))
        rows.append(dict(
            arm=arm, val_smae=val[arm].mean(), test_smae=test[arm].mean(),
            delta_vs_nopeak=diff.mean(), ci_low=diff.mean() - margin,
            ci_high=diff.mean() + margin,
            p_two_sided=stats.ttest_1samp(diff, 0).pvalue if sd > 0 else np.nan,
            seasons_better=int((diff < 0).sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "peak_pool_phase_summary_1103.csv", index=False)
    print("\nFour-season comparison (negative delta is better):")
    print(summary.round(5).to_string(index=False))

    effect_pool = test.poolonly - test.nopeak
    effect_residual = test.residualonly - test.nopeak
    interaction = test.original - test.poolonly - test.residualonly + test.nopeak
    print("\n2x2 mean effects (sMAE):", dict(
        pool_only=round(effect_pool.mean(), 5),
        residual_only=round(effect_residual.mean(), 5),
        interaction=round(interaction.mean(), 5)))

    chosen = val[["nopeak", "phasepeak"]].idxmin(axis=1)
    chosen_test = pd.Series({fold: test.loc[fold, arm] for fold, arm in chosen.items()})
    print("\nTuning-only choice (nopeak vs phasepeak):", chosen.to_dict())
    print("Chosen test mean:", round(chosen_test.mean(), 5))

    print("\nTest peak diagnostics:")
    print(secondary_season[secondary_season.split == "test"].groupby("arm")[[
        "high_smae", "high_bias", "peak_amplitude_error", "peak_timing_error"
    ]].mean().reindex(ARMS).round(5).to_string())


if __name__ == "__main__":
    main()
