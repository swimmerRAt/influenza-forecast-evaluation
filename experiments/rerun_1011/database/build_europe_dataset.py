#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ECDC ERVISS 유럽 호흡기감염 주간 데이터 → 전이학습용 단일 데이터셋 생성

출처: https://github.com/EU-ECDC/Respiratory_viruses_weekly_data
  - data/ILIARIRates.csv                       ILI/ARI 진료상담률 (연령별)
  - data/sentinelTestsDetectionsPositivity.csv 인플루엔자 검출 양성률 (국가 total만)

산출: database/europe_data.csv
  country, age_group, yearweek, date, ili, detection_rate

주의 — 데이터 특성
  * ILI 단위: 인구 10만명당 진료상담률.
    단, 키프로스·룩셈부르크·몰타는 '상담 100건당', 핀란드는 '상담 10만건당' → 단위가 다름(플래그로 표시).
  * 기간: 2022-W25 ~ (약 4개 절기). 한국 test 절기와 달력상 겹치므로,
    사전학습에 쓸 때 '동시기 타국 정보'를 쓰는 셈이라는 점을 논문에 명시해야 한다.
  * detection_rate: 국가 단위 total만 제공되어 모든 연령군에 동일 값이 복제된다.
  * 기온 없음 → 한국 피처의 avg_temp/temp_range는 결측 처리 필요.

사용:
  python database/build_europe_dataset.py --src <ECDC 저장소 경로>
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

# ILI 단위가 '10만명당'이 아닌 국가 (README 기준)
NON_STANDARD_UNIT = {"Cyprus": "per100consultations",
                     "Luxembourg": "per100consultations",
                     "Malta": "per100consultations",
                     "Finland": "per100000consultations"}
AGE_ORDER = ["0-4", "5-14", "15-64", "65+", "total"]


def yearweek_to_monday(s: pd.Series) -> pd.Series:
    """'2024-W07' → 해당 ISO 주 월요일 Timestamp."""
    return pd.to_datetime(s.str.replace("W", "", regex=False) + "-1",
                          format="%G-%V-%u", errors="coerce")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="ECDC Respiratory_viruses_weekly_data 저장소 경로")
    ap.add_argument("--out", default="database/europe_data.csv")
    ap.add_argument("--min-weeks", type=int, default=100,
                    help="이 주차 수 미만인 (국가,연령)은 제외 (기본 100)")
    args = ap.parse_args()

    src = Path(args.src) / "data"
    rates = pd.read_csv(src / "ILIARIRates.csv")
    pos = pd.read_csv(src / "sentinelTestsDetectionsPositivity.csv")

    # ── ILI 진료상담률 (연령별) ──
    ili = (rates[rates.indicator == "ILIconsultationrate"]
           .rename(columns={"countryname": "country", "age": "age_group", "value": "ili"})
           [["country", "age_group", "yearweek", "ili"]])

    # ── 인플루엔자 양성률 (국가 total) → 전 연령군에 복제 ──
    det = (pos[(pos.pathogen == "Influenza") & (pos.pathogentype == "Influenza")
               & (pos.indicator == "positivity") & (pos.age == "total")]
           .rename(columns={"countryname": "country", "value": "detection_rate"})
           [["country", "yearweek", "detection_rate"]]
           .drop_duplicates(["country", "yearweek"]))

    df = ili.merge(det, on=["country", "yearweek"], how="left")

    # ── 날짜·정렬 ──
    df["date"] = yearweek_to_monday(df["yearweek"])
    df = df.dropna(subset=["date", "ili"])
    df = df[df.age_group.isin(AGE_ORDER)]
    df["ili_unit"] = df.country.map(NON_STANDARD_UNIT).fillna("per100000population")

    # ── 커버리지 부족한 (국가, 연령) 제외 ──
    cov = df.groupby(["country", "age_group"])["yearweek"].nunique()
    keep = cov[cov >= args.min_weeks].index
    before = len(df)
    df = df.set_index(["country", "age_group"]).loc[keep].reset_index()
    print(f"커버리지 필터(>= {args.min_weeks}주): {before} → {len(df)}행")

    df = df.sort_values(["country", "age_group", "date"]).reset_index(drop=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    df[["country", "age_group", "yearweek", "date", "ili", "detection_rate", "ili_unit"]] \
        .to_csv(out, index=False, encoding="utf-8-sig")

    # ── 요약 ──
    print(f"\n저장 → {out.resolve()}")
    print(f"  행 수     : {len(df):,}")
    print(f"  국가      : {df.country.nunique()}개")
    print(f"  연령군    : {sorted(df.age_group.unique())}")
    print(f"  기간      : {df.date.min().date()} ~ {df.date.max().date()}")
    print(f"  검출률 결측: {df.detection_rate.isna().mean()*100:.1f}%")
    print(f"  비표준 단위 국가: {sorted(set(df.country) & set(NON_STANDARD_UNIT))}")
    print("\n국가별 커버리지 (total 연령 기준, 주차 수 상위 15):")
    t = df[df.age_group == "total"].groupby("country").agg(
        주차=("yearweek", "nunique"), ILI중앙값=("ili", "median"),
        ILI최대=("ili", "max"), 검출률결측률=("detection_rate", lambda s: f"{s.isna().mean()*100:.0f}%"))
    print(t.sort_values("주차", ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
