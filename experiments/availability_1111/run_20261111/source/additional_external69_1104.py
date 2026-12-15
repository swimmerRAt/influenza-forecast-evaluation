"""LOCO 69-system pretraining sensitivity on the 18 opened external systems.

Same external architecture, A_mse objective, three seeds, splits, and scores
as the existing external experiment. That experiment's eligible pretraining
pool contains 24 of the 26 base archive systems; this adds the 43 new
sources, for 67. This tests corpus enlargement, not the Korean
final four-variant, calibrated ensemble. USA evaluation excludes all CDC HHS
regions because they derive from the same underlying ILINet source.
"""
import os
os.environ["EXT_DR_LAG"] = "1"
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import external_corpus as EC
from external_val import country_frames
from train import BASE, RES

OUT = RES / "additional_1104" / "external69"


def big_items(base_countries):
    d = pd.read_csv(BASE / "data" / "panel" / "pretrain_big.csv", parse_dates=["date"])
    iso = d.date.dt.isocalendar()
    d["iy"] = iso.year.astype(int)
    d["iw"] = iso.week.astype(int)
    d["season"] = np.where(d.iw >= 36, d.iy, d.iy-1)
    cov = (((d.iy > 2020) | ((d.iy == 2020) & (d.iw >= 14))) &
           ((d.iy < 2022) | ((d.iy == 2022) & (d.iw <= 22))))
    d["ok"] = d.ili.notna() & ~cov
    # The historical external pretraining code used country_frames(), which
    # retains only 24 of the 26 base archive systems. Keep that exact base
    # pool, then add the 43 sources from the enlarged archive. This isolates
    # the additions without silently adding the two omitted base systems.
    return [(c, g.sort_values("date").reset_index(drop=True))
            for c, g in d.groupby("country")
            if c in base_countries or c.startswith(("FluID|", "CDC|"))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = country_frames()
    eligible = set(pd.read_csv(RES / "external_preds_p1b_1103.csv", usecols=["country"]).country)
    items = big_items(set(frames))
    if len(items) != len(frames) + 43:
        raise RuntimeError(f"Expected {len(frames)} historical + 43 new sources, got {len(items)}")
    print(f"eligible={len(eligible)} historical_pool={len(frames)} expanded_pool={len(items)}", flush=True)
    for country in sorted(eligible):
        if country not in frames:
            raise RuntimeError(f"Missing external country {country}")
        g, seasons = frames[country]
        # Leave out the evaluated series. For USA, all HHS regions are the
        # same ILINet source and must also be removed.
        pool = [(c, q) for c, q in items
                if c != country and not (country == "USA" and c.startswith("CDC|"))]
        for seed in (0, 1, 2):
            p = OUT / f"{country}_s{seed}.csv"
            cp = OUT / f"{country}_s{seed}_ctx.csv"
            if p.exists() and cp.exists():
                continue
            rows, ctx = EC.run_country(country, g, seasons, pool,
                                       "peakaware_nocross", "A_mse", seed)
            if not rows or ctx is None:
                raise RuntimeError(f"Empty output: {country} s{seed}")
            pd.DataFrame(rows, columns=EC.COLS).to_csv(p, index=False)
            pd.DataFrame([ctx]).to_csv(cp, index=False)
            print(f"saved {country} s{seed} rows={len(rows)} n_pool={ctx['n_pool']}", flush=True)


if __name__ == "__main__":
    main()
