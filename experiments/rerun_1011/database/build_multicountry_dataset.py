#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
다국가 ILI 통합 데이터셋 — 국가 보편성(leave-one-country-out) 검증용

입력
  data/processed/aged_data/kr_ili_*_daily.csv   한국 연령별 (일별 → 주간 집계)
  us_data.csv                                   미국 (일별 → 주간 집계)
  database/china_data.csv                       홍콩 (주간)
  database/japan_data.csv                       일본 (주간, ILI는 보고 건수)
  database/europe_data.csv                      유럽 23개국 연령별 (주간)

출력
  database/multicountry_ili_weekly.csv
    region_id, country, age_group, date, iso_year, iso_week, season, ili, detection_rate

  ★ 모든 국가가 age_group='total' 행을 갖는다.
    - 유럽/미국/홍콩: 원자료가 제공하는 total
    - 한국: 연령군을 **인구 가중평균**해 산출 (ILI가 인구당 비율이므로 가중평균이 올바른 집계)
        ILI_total[t] = Σ_a ( ILI_a[t] × pop_a ) / Σ_a pop_a
      인구는 database/population_weights.csv (UN WPP 2024, 연도별) 사용.
      이 집계법은 유럽 7개국에서 ECDC 공식 total과 대조해 검증했다
      (평균 상관 0.995, 비율 0.996 / 단순평균은 비율 1.443로 부정확).
    → 국가 단위 분석은 이 파일에서 age_group=='total'만 뽑아 쓰면 된다.

설계 원칙
  * 한 행 = 한 (국가, 연령군, 주). region_id가 시계열 하나를 식별한다.
  * 공통 피처는 ILI와 검출률뿐이다 — 유럽에 기온이 없어 기온은 제외했다.
    (보편 모델은 ILI + 검출률 + 달력만으로 동작해야 한다는 설계 선택)
  * ILI 원값은 국가마다 단위·스케일이 다르다(최대 3자리수). 정규화는 학습 단계에서
    국가별로 수행하며, 여기서는 원값을 그대로 보존한다.
  * 절기 = ISO 27주 ~ 다음해 26주 (북반구 기준).

사용:
  python database/build_multicountry_dataset.py
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KR_AGES = ["0-6", "7-12", "13-18", "19-49", "50-64", "65+"]
POP_WEIGHTS = ROOT / "database" / "population_weights.csv"
# 유럽: 완주 절기>=3 & 주차>=150 통과 국가 16개.
# LOCO 검정력 확보가 우선이라 피크/저점·검출률 조건은 걸지 않는다
# (신호가 약한 국가도 포함해야 "어떤 국가에서 되고 안 되는가"를 말할 수 있다).
# ECDC 자료에 있는 유럽 국가 전체. 배제는 --min-weeks 커버리지 기준으로만 한다
# (이전에는 이 목록이 16개국으로 하드코딩돼 Austria/Croatia/France/Hungary/Latvia/
#  Norway/Spain 7개국이 근거 없이 빠져 있었다)
EU_DEFAULT = ["Austria", "Belgium", "Croatia", "Czechia", "Denmark", "Estonia", "Finland",
              "France", "Greece", "Hungary", "Iceland", "Ireland", "Latvia", "Lithuania",
              "Luxembourg", "Malta", "Netherlands", "Norway", "Poland", "Romania",
              "Slovakia", "Slovenia", "Spain"]


def to_weekly(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """일별 → ISO 주간 평균. date는 해당 주 월요일로 통일."""
    iso = df["date"].dt.isocalendar()
    df = df.assign(iso_year=iso.year.astype(int).values, iso_week=iso.week.astype(int).values)
    g = df.groupby(["iso_year", "iso_week"], as_index=False)[value_cols].mean()
    g["date"] = pd.to_datetime(
        g.iso_year.astype(str) + "-" + g.iso_week.astype(str).str.zfill(2) + "-1",
        format="%G-%V-%u", errors="coerce")
    return g.dropna(subset=["date"])


def season_of(y: int, w: int) -> str:
    return f"{y}-{y+1}" if w >= 27 else f"{y-1}-{y}"


def finalize(d: pd.DataFrame, country: str, age: str) -> pd.DataFrame:
    iso = d["date"].dt.isocalendar()
    d = d.assign(iso_year=iso.year.astype(int).values, iso_week=iso.week.astype(int).values)
    d["season"] = [season_of(y, w) for y, w in zip(d.iso_year, d.iso_week)]
    d["country"] = country
    d["age_group"] = age
    d["region_id"] = f"{country}|{age}"
    keep = ["region_id", "country", "age_group", "date", "iso_year", "iso_week",
            "season", "ili", "detection_rate"]
    for c in ("ili", "detection_rate"):
        if c not in d:
            d[c] = np.nan
    return d.sort_values("date")[keep].reset_index(drop=True)


def population_weighted_total(parts: list[pd.DataFrame], country: str,
                              weights_path: Path) -> pd.DataFrame | None:
    """연령군별 ILI → 인구가중 전국 ILI (age_group='total' 행 생성)."""
    if not weights_path.exists():
        print(f"  ⚠️  인구 가중치 파일 없음: {weights_path}\n"
              f"      → python database/build_population_weights.py --wpp <WPP csv.gz> 먼저 실행")
        return None
    w = pd.read_csv(weights_path)
    w = w[(w.country == country) & (w.age_group != "total")]
    if w.empty:
        print(f"  ⚠️  {country} 인구 가중치 없음 — total 생략"); return None

    d = pd.concat([p for p in parts if p.country.iloc[0] == country], ignore_index=True)
    ili = d.pivot_table(index="date", columns="age_group", values="ili")
    det = d.pivot_table(index="date", columns="age_group", values="detection_rate")
    wp = w.pivot_table(index="year", columns="age_group", values="weight")
    ages = [a for a in wp.columns if a in ili.columns]
    ili = ili[ages].dropna(how="all")

    yrs = pd.Index(ili.index.year).to_numpy().clip(max=int(wp.index.max()))
    W = wp.loc[yrs, ages].to_numpy()
    V = ili.to_numpy(float)
    m = ~np.isnan(V)
    Wm = np.where(m, W, 0.0)
    den = Wm.sum(axis=1)
    tot = np.where(den > 0, np.nansum(np.where(m, V, 0.0) * Wm, axis=1) / np.maximum(den, 1e-12), np.nan)

    out = pd.DataFrame({"date": ili.index, "ili": tot,
                        "detection_rate": det.reindex(ili.index)[ages].mean(axis=1).to_numpy()})
    print(f"  ✔ {country} total 생성: 인구가중 집계 ({len(ages)}개 연령군, {len(out)}주)")
    return finalize(out, country, "total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "database" / "multicountry_ili_weekly.csv"))
    ap.add_argument("--eu-countries", nargs="+", default=EU_DEFAULT)
    ap.add_argument("--min-weeks", type=int, default=100)
    ap.add_argument("--pop-weights", default=str(POP_WEIGHTS),
                    help="인구 가중치 CSV (build_population_weights.py 산출물)")
    args = ap.parse_args()

    parts = []

    # ── 한국 (연령별, 일별 → 주간) ──
    for age in KR_AGES:
        p = ROOT / "data" / "processed" / "aged_data" / f"kr_ili_{age}_daily.csv"
        if not p.exists():
            print(f"  ⚠️  없음: {p}"); continue
        d = pd.read_csv(p, parse_dates=["date"])
        d = to_weekly(d, ["ili", "detection_rate"])
        parts.append(finalize(d, "Korea", age))

    # ── 미국 (전국, 일별 → 주간) ──
    p = ROOT / "us_data.csv"
    if p.exists():
        d = pd.read_csv(p, parse_dates=["date"])
        d = to_weekly(d, ["ili", "detection_rate"])
        parts.append(finalize(d, "USA", "total"))

    # ── 홍콩 (주간) ──
    p = ROOT / "database" / "china_data.csv"
    if p.exists():
        d = pd.read_csv(p, parse_dates=["date"])
        parts.append(finalize(d[["date", "ili", "detection_rate"]], "HongKong", "total"))

    # ── 일본 (주간) ──
    # ILI가 주간 보고 '건수'라 다른 나라(비율)와 단위가 다르지만, 학습은 국가별
    # z-정규화 후에 이뤄지므로 전이되는 것은 크기가 아니라 곡선의 모양이다.
    # 검출률은 전 기간 결측 → 결측 마스크 채널이 이를 명시적으로 구분한다.
    p = ROOT / "database" / "japan_data.csv"
    if p.exists():
        d = pd.read_csv(p, parse_dates=["date"])
        d = to_weekly(d[["date", "ili"]], ["ili"])
        parts.append(finalize(d, "Japan", "total"))

    # ── 유럽 (연령별, 주간) ──
    p = ROOT / "database" / "europe_data.csv"
    if p.exists():
        e = pd.read_csv(p, parse_dates=["date"])
        e = e[e.country.isin(args.eu_countries)]
        for (c, age), g in e.groupby(["country", "age_group"]):
            parts.append(finalize(g[["date", "ili", "detection_rate"]].copy(), c, age))

    # ── total이 없는 국가는 인구가중으로 생성 ──
    have_total = {p.country.iloc[0] for p in parts if p.age_group.iloc[0] == "total"}
    for country in sorted({p.country.iloc[0] for p in parts} - have_total):
        t = population_weighted_total(parts, country, Path(args.pop_weights))
        if t is not None:
            parts.append(t)

    df = pd.concat(parts, ignore_index=True)

    # ── 커버리지 필터 ──
    cov = df.groupby("region_id")["date"].nunique()
    keep = cov[cov >= args.min_weeks].index
    before = df.region_id.nunique()
    df = df[df.region_id.isin(keep)].reset_index(drop=True)
    print(f"커버리지 필터(>= {args.min_weeks}주): 시계열 {before} → {df.region_id.nunique()}개")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\n저장 → {out}")
    print(f"  행 수      : {len(df):,}")
    print(f"  국가       : {df.country.nunique()}개  {sorted(df.country.unique())}")
    print(f"  시계열     : {df.region_id.nunique()}개")
    print(f"  기간       : {df.date.min().date()} ~ {df.date.max().date()}")
    print(f"  검출률 결측 : {df.detection_rate.isna().mean()*100:.1f}%")
    nt = df[df.age_group == "total"].country.nunique()
    print(f"  total 보유 국가: {nt}/{df.country.nunique()}개")
    s = df.groupby("country").agg(시계열=("region_id", "nunique"), 주차=("date", "nunique"),
                                  절기=("season", "nunique"), ILI중앙=("ili", "median"),
                                  ILI최대=("ili", "max"),
                                  검출률결측=("detection_rate", lambda x: f"{x.isna().mean()*100:.0f}%"))
    print("\n국가별:")
    print(s.sort_values("주차", ascending=False).to_string())


if __name__ == "__main__":
    main()
