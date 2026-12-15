"""
주간 ILI 패널 구축 (논문 실험용 정본 데이터셋).

입력 : data/weekly/kr_weekly_{age}.csv  (date, ili, detection_rate, min_temp, max_temp)
출력 : data/panel/kr_weekly_panel.csv   (전 연령군 long-format, 파생 피처 포함, valid 플래그)
       data/panel/pretrain_{hk,us,jp}.csv

설계서 §2 반영:
  - 주간 원자료를 정본으로 사용 (일별 보간본 폐기)
  - COVID 억제기(2020-W14 ~ 2022-W22)를 전 연령군에서 제외 (valid=False)
    · 19-49는 해당 구간이 합성 데이터라 복구 불가 → 연령군 간 처리 통일을 위해 전체 제외
  - 누락 파생 피처 생성: week_sin/cos, days_since_peak, avg_temp, temp_range, lag
  - 모든 파생은 인과적(과거만 참조)
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "data" / "panel"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_GROUPS = ["<1", "1-6", "7-12", "13-18", "19-49", "50-64", "65+"]  # KDCA 연령 7군 원값 (1012 재실행)

# COVID 억제기 (ISO year-week)
COVID_START = (2020, 14)
COVID_END   = (2022, 22)

LAGS = {"ili": [1, 2, 3], "avg_temp": [1, 2], "detection_rate": [1, 2]}
PEAK_WINDOW = 12  # days_since_peak 후방 참조 창 (주)


def _iso(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    iso = df["date"].dt.isocalendar()
    df["iso_year"] = iso.year.astype(int).values
    df["iso_week"] = iso.week.astype(int).values
    return df


def covid_mask(df: pd.DataFrame) -> pd.Series:
    y, w = df["iso_year"], df["iso_week"]
    after_start = (y > COVID_START[0]) | ((y == COVID_START[0]) & (w >= COVID_START[1]))
    before_end  = (y < COVID_END[0])   | ((y == COVID_END[0])   & (w <= COVID_END[1]))
    return after_start & before_end


def days_since_peak(ili: np.ndarray, window: int = PEAK_WINDOW) -> np.ndarray:
    """각 시점 t에서 [t-window+1, t] 구간 최고값 이후 경과 주 수 (인과적)."""
    out = np.zeros(len(ili))
    for i in range(len(ili)):
        s = max(0, i - window + 1)
        seg = ili[s:i + 1]
        if np.all(np.isnan(seg)):
            out[i] = np.nan
        else:
            out[i] = float(i - (s + int(np.nanargmax(seg))))
    return out


def season_of(dates: pd.Series) -> pd.Series:
    """인플루엔자 절기: W36 ~ 이듬해 W35 → 시작 연도로 표기."""
    iso = dates.dt.isocalendar()
    y, w = iso.year.astype(int).values, iso.week.astype(int).values
    return pd.Series(np.where(w >= 36, y, y - 1), index=dates.index)


def build_age_frame(age: str) -> pd.DataFrame:
    f = BASE / "data" / "weekly" / f"kr_weekly_{age}.csv"
    d = pd.read_csv(f)
    d.columns = [c.strip("﻿") for c in d.columns]
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)

    # --- 공통 주간 격자에 재색인 (19-49의 2025-12-22 결측 등 보정) ---
    full = pd.date_range(d["date"].min(), d["date"].max(), freq="7D")
    n_missing = len(set(full) - set(d["date"]))
    d = d.set_index("date").reindex(full).rename_axis("date").reset_index()

    d = _iso(d)
    d["age_group"] = age
    d["season"] = season_of(d["date"])

    # --- 기본 파생 ---
    d["avg_temp"]   = (d["min_temp"] + d["max_temp"]) / 2.0
    d["temp_range"] = d["max_temp"] - d["min_temp"]

    # --- COVID 억제기 마스킹 (관측치 자체를 NaN 처리) ---
    cm = covid_mask(d)
    obs_cols = ["ili", "detection_rate", "min_temp", "max_temp", "avg_temp", "temp_range"]
    d.loc[cm, ["ili", "detection_rate"]] = np.nan

    # --- 기상 결측만 보간 (ILI/detection_rate은 보간하지 않음: 누수 방지) ---
    for c in ["min_temp", "max_temp", "avg_temp", "temp_range"]:
        d[c] = d[c].interpolate(limit_direction="both")

    # --- 계절성 (인과적, 달력 정보) ---
    d["week_sin"] = np.sin(2 * np.pi * d["iso_week"] / 52.0)
    d["week_cos"] = np.cos(2 * np.pi * d["iso_week"] / 52.0)

    # --- peak 관련 (인과적) ---
    d["days_since_peak"] = days_since_peak(d["ili"].to_numpy(float))

    # --- 차분 / lag ---
    d["delta_ili"] = d["ili"].diff()
    for base, lags in LAGS.items():
        for L in lags:
            d[f"{base}_lag{L}"] = d[base].shift(L)

    # --- valid: 타깃과 자기회귀 입력이 모두 실측인 시점 ---
    d["observed"] = d["ili"].notna()
    d["valid"] = d["observed"] & d["delta_ili"].notna() & d["ili_lag3"].notna()
    d["covid_masked"] = cm.values

    d.attrs["n_missing_weeks"] = n_missing
    return d


FEATURES = [
    "delta_ili", "detection_rate", "avg_temp", "temp_range",
    "week_sin", "week_cos", "days_since_peak",
    "ili_lag1", "ili_lag2", "ili_lag3",
    "avg_temp_lag1", "avg_temp_lag2",
    "detection_rate_lag1", "detection_rate_lag2",
]
TARGET = "ili"


def build_panel() -> pd.DataFrame:
    frames = []
    print("=" * 70)
    print("주간 패널 구축")
    print("=" * 70)
    for age in AGE_GROUPS:
        d = build_age_frame(age)
        nm = d.attrs["n_missing_weeks"]
        print(f"  {age:6s} rows={len(d):4d}  격자보정={nm}주  "
              f"COVID제외={int(d['covid_masked'].sum()):3d}주  "
              f"valid={int(d['valid'].sum()):3d}주  "
              f"ili[{d['ili'].min():.1f}, {d['ili'].max():.1f}]")
        frames.append(d)
    panel = pd.concat(frames, ignore_index=True)
    return panel


def build_pretrain() -> dict:
    """사전학습용 주간 데이터 (HK / US / Japan). 전부 주간으로 통일."""
    out = {}

    # --- HongKong ---
    hk = pd.read_csv(BASE / "database" / "china_data.csv")
    hk.columns = [c.strip("﻿") for c in hk.columns]
    hk["date"] = pd.to_datetime(hk["date"])
    hk = hk.sort_values("date").reset_index(drop=True).rename(columns={"temperature": "avg_temp"})
    hk["temp_range"] = np.nan
    out["hk"] = hk

    # --- USA (multicountry에서 추출) ---
    mc = pd.read_csv(BASE / "database" / "multicountry_ili_weekly.csv")
    us = mc[mc["country"] == "USA"].copy()
    us["date"] = pd.to_datetime(us["date"])
    us = us.sort_values("date").reset_index(drop=True)[["date", "ili", "detection_rate"]].copy()
    us["avg_temp"] = np.nan
    us["temp_range"] = np.nan
    out["us"] = us

    # --- Japan: ILI가 비율이 아니라 환자수(최대 317,812) 단위라 제외 ---

    print("\n" + "=" * 70)
    print("사전학습 데이터 (주간 통일)")
    print("=" * 70)
    for k, v in out.items():
        v = _iso(v)
        v["week_sin"] = np.sin(2 * np.pi * v["iso_week"] / 52.0)
        v["week_cos"] = np.cos(2 * np.pi * v["iso_week"] / 52.0)
        v["days_since_peak"] = days_since_peak(v["ili"].to_numpy(float))
        v["delta_ili"] = v["ili"].diff()
        for base, lags in LAGS.items():
            if base not in v.columns:
                continue
            for L in lags:
                v[f"{base}_lag{L}"] = v[base].shift(L)
        for c in FEATURES:
            if c not in v.columns:
                v[c] = np.nan
        v["valid"] = v["ili"].notna() & v["ili_lag3"].notna()
        out[k] = v
        print(f"  {k.upper():3s} rows={len(v):5d}  {v['date'].min().date()} ~ {v['date'].max().date()}  "
              f"ili[{v['ili'].min():.1f}, {v['ili'].max():.1f}]")
    return out


if __name__ == "__main__":
    panel = build_panel()
    panel.to_csv(OUT_DIR / "kr_weekly_panel.csv", index=False)
    print(f"\n저장 → {OUT_DIR / 'kr_weekly_panel.csv'}  ({len(panel)} rows)")

    pre = build_pretrain()
    for k, v in pre.items():
        v.to_csv(OUT_DIR / f"pretrain_{k}.csv", index=False)
        print(f"저장 → pretrain_{k}.csv")

    # --- 시즌 요약 ---
    print("\n" + "=" * 70)
    print("시즌별 피크 (valid 구간만)")
    print("=" * 70)
    v = panel[panel["valid"]]
    t = v.pivot_table(index="season", columns="age_group", values="ili", aggfunc="max")
    t = t[AGE_GROUPS]
    print(t.round(1).to_string())
    print("\n시즌별 valid 주 수:")
    print(v.pivot_table(index="season", columns="age_group", values="valid", aggfunc="sum")[AGE_GROUPS].to_string())
