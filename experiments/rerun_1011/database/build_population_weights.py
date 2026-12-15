#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UN WPP 원본(62MB)에서 필요한 국가·연령군 인구만 추출해 경량 캐시 생성.

출처: UN World Population Prospects 2024, 단일연령별 인구 (Medium variant)
      https://population.un.org/wpp/
      WPP2024_PopulationBySingleAgeSex_Medium_1950-2023.csv.gz

출력: database/population_weights.csv
      country, year, age_group, population, weight
      (weight = 해당 국가·연도 내 연령군 인구 비중, 합=1)

이 캐시가 있으면 이후 집계 스크립트는 62MB 원본 없이 동작한다.

사용:
  python database/build_population_weights.py --wpp <WPP csv.gz 경로>
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# ILI 데이터의 연령 구분에 맞춘 밴드
BANDS = {
    "Korea":  {"0-6": (0, 6), "7-12": (7, 12), "13-18": (13, 18),
               "19-49": (19, 49), "50-64": (50, 64), "65+": (65, 200)},
    "_EU":    {"0-4": (0, 4), "5-14": (5, 14), "15-64": (15, 64), "65+": (65, 200)},
}
WPP_NAME = {"Korea": "Republic of Korea", "USA": "United States of America",
            "HongKong": "China, Hong Kong SAR",
            "Belgium": "Belgium", "Czechia": "Czechia", "Denmark": "Denmark",
            "Estonia": "Estonia", "Finland": "Finland", "Greece": "Greece",
            "Iceland": "Iceland", "Ireland": "Ireland", "Lithuania": "Lithuania",
            "Luxembourg": "Luxembourg", "Malta": "Malta", "Netherlands": "Netherlands",
            "Poland": "Poland", "Romania": "Romania", "Slovakia": "Slovakia",
            "Slovenia": "Slovenia"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wpp", required=True)
    ap.add_argument("--out", default=str(ROOT / "database" / "population_weights.csv"))
    ap.add_argument("--years", nargs=2, type=int, default=[2000, 2023])
    args = ap.parse_args()

    want = set(WPP_NAME.values())
    keep = []
    print("WPP 스트리밍 추출 중...")
    for ch in pd.read_csv(args.wpp, compression="gzip", chunksize=500_000, low_memory=False,
                          usecols=["Location", "Time", "AgeGrpStart", "PopTotal"]):
        m = ch[ch.Location.isin(want) & ch.Time.between(*args.years)]
        if len(m):
            keep.append(m)
    wpp = pd.concat(keep, ignore_index=True)
    inv = {v: k for k, v in WPP_NAME.items()}
    wpp["country"] = wpp.Location.map(inv)

    rows = []
    for country, g in wpp.groupby("country"):
        bands = BANDS.get(country, BANDS["_EU"])
        for yr, gy in g.groupby("Time"):
            pops = {k: float(gy[(gy.AgeGrpStart >= a) & (gy.AgeGrpStart <= b)].PopTotal.sum()) * 1000
                    for k, (a, b) in bands.items()}
            tot = sum(pops.values())
            if tot <= 0:
                continue
            for k, v in pops.items():
                rows.append(dict(country=country, year=int(yr), age_group=k,
                                 population=round(v), weight=v / tot))
            rows.append(dict(country=country, year=int(yr), age_group="total",
                             population=round(tot), weight=1.0))

    out = pd.DataFrame(rows).sort_values(["country", "year", "age_group"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n저장 → {args.out}  ({len(out):,}행, {out.country.nunique()}개국, "
          f"{out.year.min()}~{out.year.max()}년)")
    k = out[(out.country == "Korea") & (out.year == 2023) & (out.age_group != "total")]
    print("\n한국 2023 가중치:")
    for _, r in k.iterrows():
        print(f"  {r.age_group:7s} {r.population:14,.0f}명   {r.weight:.4f}")


if __name__ == "__main__":
    main()
