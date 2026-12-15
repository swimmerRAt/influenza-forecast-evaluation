"""1012-개선 큰 사전학습 코퍼스 (docs/protocol_1012_corpus_joint.md).

pretrain_multi(26 시스템) + WHO FluID 국가별 전연령 ILI(=ILI_CASE/ILI_OUTPATIENTS×1000) + 미국 CDC ILINet HHS 10개 지역(wILI).
한국(남·북)은 넣지 않는다. 기존 26개 시스템과 겹치는 국가(유럽 23·미국·홍콩·일본)는 FluID 에서 빼 중복을 막는다.
계열 조건: 유효 주 150 이상, 3개 절기 이상. COVID 제외 구간은 한국과 같게 모든 계열에 적용.
출력: data/panel/pretrain_big.csv(전부), pretrain_bignh.csv(북반구 온대권만 + 기존 26).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import data_prep as DP

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "corpus_raw"
NH_TEMPERATE = {"FLU_CNT_ASIA", "FLU_EST_ASIA", "FLU_EST_EUR", "FLU_NTH_EUR", "FLU_SW_EUR", "FLU_NRT_AMR", "FLU_NRT_AFR", "FLU_WST_ASIA"}
EXIST = {"Austria", "Belgium", "Croatia", "Czechia", "Denmark", "Estonia", "Finland", "France", "Greece", "Hungary", "Iceland",
         "Ireland", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Norway", "Poland", "Romania", "Slovakia",
         "Slovenia", "Spain", "United States of America", "China, Hong Kong SAR", "Japan"}


def finalize(df, name):
    """date, ili(+detection_rate) → pretrain_multi 와 같은 열."""
    v = df.sort_values("date").drop_duplicates("date").set_index("date")
    grid = pd.date_range(v.index.min(), v.index.max(), freq="7D")
    v = v.reindex(grid).rename_axis("date").reset_index()
    v = DP._iso(v)
    v.loc[DP.covid_mask(v), ["ili", "detection_rate"]] = np.nan
    v["week_sin"] = np.sin(2 * np.pi * v["iso_week"] / 52.0); v["week_cos"] = np.cos(2 * np.pi * v["iso_week"] / 52.0)
    v["days_since_peak"] = DP.days_since_peak(v["ili"].to_numpy(float))
    v["delta_ili"] = v["ili"].diff()
    for b, lags in DP.LAGS.items():
        if b in v.columns:
            for L in lags: v[f"{b}_lag{L}"] = v[b].shift(L)
    for c in DP.FEATURES:
        if c not in v.columns: v[c] = np.nan
    v["valid"] = v["ili"].notna() & v["ili_lag3"].notna()
    v["country"] = name
    return v


def ok(v):
    s = v[v.valid]; seas = np.where(s.iso_week >= 36, s.iso_year, s.iso_year - 1)
    return v.valid.sum() >= 150 and len(set(seas)) >= 3 and s.ili.std() > 1e-6


def main():
    base = pd.read_csv(BASE / "data" / "panel" / "pretrain_multi.csv", parse_dates=["date"])
    f = pd.read_csv(RAW / "who_fluid_epi.csv", low_memory=False, parse_dates=["ISO_WEEKSTARTDATE"])
    f = f[f.AGEGROUP_CODE.isin(["ALL", "All"]) & ~f.COUNTRY_AREA_TERRITORY.str.contains("Korea") & ~f.COUNTRY_AREA_TERRITORY.isin(EXIST)]
    g = f.groupby(["COUNTRY_AREA_TERRITORY", "ISO_WEEKSTARTDATE"]).agg(c=("ILI_CASE", "sum"), n=("ILI_OUTPATIENTS", "sum"),
                                                                      itz=("ITZ", "first"))
    g = g[(g.n > 0) & (g.c >= 0)].reset_index()
    g["ili"] = 1000 * g.c / g.n
    parts_all, parts_nh, rep = [], [], []
    for c, x in g.groupby("COUNTRY_AREA_TERRITORY"):
        v = finalize(x.rename(columns={"ISO_WEEKSTARTDATE": "date"})[["date", "ili"]].assign(detection_rate=np.nan), f"FluID|{c}")
        if not ok(v): continue
        parts_all.append(v); itz = x.itz.mode().iat[0] if x.itz.notna().any() else None
        if itz in NH_TEMPERATE: parts_nh.append(v)
        rep.append((c, itz, int(v.valid.sum())))
    p = RAW / "cdc_ilinet_hhs.csv"
    if p.exists():
        h = pd.read_csv(p)
        for r, x in h.groupby("region"):
            x = x.assign(date=[pd.Timestamp.fromisocalendar(int(e) // 100, min(int(e) % 100, 52), 1) for e in x.epiweek])
            v = finalize(x[["date"]].assign(ili=x.wili.values, detection_rate=np.nan), f"CDC|{r}")
            if ok(v): parts_all.append(v); parts_nh.append(v); rep.append((r, "FLU_NRT_AMR", int(v.valid.sum())))
    cols = list(base.columns)
    big = pd.concat([base] + [v[cols] for v in parts_all], ignore_index=True)
    bnh = pd.concat([base] + [v[cols] for v in parts_nh], ignore_index=True)
    big.to_csv(BASE / "data" / "panel" / "pretrain_big.csv", index=False)
    bnh.to_csv(BASE / "data" / "panel" / "pretrain_bignh.csv", index=False)
    print("base systems", base.country.nunique(), "| big", big.country.nunique(), "| bignh", bnh.country.nunique())
    print("valid weeks base/big/bignh", int(base.valid.sum()), int(big.valid.sum()), int(bnh.valid.sum()))
    pd.DataFrame(rep, columns=["series", "itz", "valid_weeks"]).to_csv(BASE / "data" / "panel" / "pretrain_big_series.csv", index=False)


if __name__ == "__main__":
    main()
