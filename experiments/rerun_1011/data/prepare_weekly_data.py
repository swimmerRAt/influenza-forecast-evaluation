"""
일별(daily) 나이별 ILI CSV → 주간(weekly) 집계 스크립트.

[입력]
  data/processed/aged_data/kr_ili_{age}_daily.csv
    컬럼: date, age_group, ili, detection_rate, delta_ili,
           min_temp, max_temp, daily_rain, avg_humidity
  doc/test_ili_origin.csv  (19-49 대용: year, week, ili)

[출력]
  data/weekly/kr_weekly_{age}.csv
    컬럼: date(월요일), ili, detection_rate, min_temp, max_temp

[집계 규칙]
  date          → ISO 주차 월요일 (W-MON label='left', closed='left')
  ili           → 주평균 (daily 값이 주간 ILI를 7일에 걸쳐 보간한 값)
  detection_rate→ 주평균
  min_temp      → 주내 최저 (min_temp 열의 min)
  max_temp      → 주내 최고 (max_temp 열의 max)

[19-49 대체 근거]
  test_ili_origin.csv(총 ILI)와 0101.csv(19-49세 ILI)를 비교하면
  2025 W48 이후 두 값이 정확히 일치하고,
  초기에도 높은 상관(≥0.97)을 보임.
  따라서 총 ILI를 19-49 ILI 대리(proxy)로 사용하고,
  weather 는 0-6세 일별 파일에서 동일하게 차용함.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

# ── 경로 설정 ────────────────────────────────────────────────────────────────
PROJECT   = Path(__file__).resolve().parent.parent   # influenza_prediction_model/
DAILY_DIR = PROJECT / 'data' / 'processed' / 'aged_data'
TOTAL_ILI = PROJECT / 'doc' / 'test_ili_origin.csv'
OUT_DIR   = PROJECT / 'data' / 'weekly'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 연령대 레이블 → 일별 파일 매핑
DAILY_FILES = {
    '0-6':   DAILY_DIR / 'kr_ili_0-6_daily.csv',
    '7-12':  DAILY_DIR / 'kr_ili_7-12_daily.csv',
    '13-18': DAILY_DIR / 'kr_ili_13-18_daily.csv',
    '50-64': DAILY_DIR / 'kr_ili_50-64_daily.csv',
    '65+':   DAILY_DIR / 'kr_ili_65+_daily.csv',
}


def aggregate_to_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    """일별 DataFrame → 월요일 기준 주별 집계."""
    df = df_daily.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').set_index('date')

    rule = 'W-MON'   # 월요일 시작, 해당 주 레이블은 월요일

    agg = pd.DataFrame({
        'ili':            df['ili'].resample(rule, label='left', closed='left').mean(),
        'detection_rate': df['detection_rate'].resample(rule, label='left', closed='left').mean(),
        'min_temp':       df['min_temp'].resample(rule, label='left', closed='left').min(),
        'max_temp':       df['max_temp'].resample(rule, label='left', closed='left').max(),
    }).dropna()

    agg.index.name = 'date'
    result = agg.reset_index()
    result['date'] = result['date'].dt.strftime('%Y-%m-%d')
    for col in ['ili', 'detection_rate', 'min_temp', 'max_temp']:
        result[col] = result[col].round(3)
    return result


def build_19_49_weekly(weather_ref_age: str = '0-6') -> pd.DataFrame:
    """
    test_ili_origin.csv(총 ILI, 주별) + 0-6세 날씨 → 19-49 주별 DataFrame.

    총 ILI를 19-49 proxy로 사용.
    날씨(min_temp, max_temp, detection_rate)는 0-6세 일별 파일에서 주별 집계.
    """
    # ── 총 ILI: year+week → ISO 월요일 날짜 변환 ─────────────────────────
    tot = pd.read_csv(TOTAL_ILI)
    tot.columns = [c.strip() for c in tot.columns]

    def yw_to_monday(year: int, week: int) -> pd.Timestamp | None:
        try:
            return pd.Timestamp.fromisocalendar(int(year), int(week), 1)
        except ValueError:
            return None  # 53주 등 비정상 주차 제거

    tot['date'] = tot.apply(lambda r: yw_to_monday(r['year'], r['week']), axis=1)
    tot = tot.dropna(subset=['date'])
    tot = tot[['date', 'ili']].rename(columns={'ili': 'ili'}).sort_values('date')
    tot = tot.drop_duplicates('date')        # 중복 주 제거

    # ── 날씨/detection_rate: weather_ref_age 일별 파일에서 집계 ───────────
    df_ref = pd.read_csv(DAILY_FILES[weather_ref_age])
    df_ref['date'] = pd.to_datetime(df_ref['date'])
    df_ref = df_ref.sort_values('date').set_index('date')
    rule = 'W-MON'
    weather = pd.DataFrame({
        'detection_rate': df_ref['detection_rate'].resample(rule, label='left', closed='left').mean(),
        'min_temp':       df_ref['min_temp'].resample(rule, label='left', closed='left').min(),
        'max_temp':       df_ref['max_temp'].resample(rule, label='left', closed='left').max(),
    }).dropna().reset_index()

    merged = pd.merge(tot, weather, on='date', how='inner')
    merged = merged[['date', 'ili', 'detection_rate', 'min_temp', 'max_temp']]
    merged['date'] = pd.to_datetime(merged['date']).dt.strftime('%Y-%m-%d')
    return merged


def main():
    print("=" * 60)
    print("일별 → 주별 집계 (6 연령대)")
    print("=" * 60)

    # ── 5개 연령대: 일별 집계 ─────────────────────────────────────────────
    for age, fpath in DAILY_FILES.items():
        df_daily = pd.read_csv(fpath)
        df_weekly = aggregate_to_weekly(df_daily)

        out_path = OUT_DIR / f'kr_weekly_{age}.csv'
        df_weekly.to_csv(out_path, index=False)

        start = df_weekly['date'].iloc[0]
        end   = df_weekly['date'].iloc[-1]
        print(f"  [{age:>5s}]  {len(df_weekly):>4d}주  ({start} ~ {end})  → {out_path.name}")

    # ── 19-49: test_ili_origin 기반 대체 ──────────────────────────────────
    df_1949 = build_19_49_weekly()
    out_path = OUT_DIR / 'kr_weekly_19-49.csv'
    df_1949.to_csv(out_path, index=False)

    start = df_1949['date'].iloc[0]
    end   = df_1949['date'].iloc[-1]
    print(f"  [19-49]  {len(df_1949):>4d}주  ({start} ~ {end})  → {out_path.name}")
    print()
    print("⚠  19-49는 총 ILI proxy 사용. 정확한 데이터로 교체 권장.")
    print("   (CDC gfid_etl_ds_0101 파일 다운로드 후 database/merge_data.py 실행)")
    print()
    print(f"✅ 완료. 출력 디렉터리: {OUT_DIR}")
    print()

    # ── 요약 출력 ──────────────────────────────────────────────────────────
    print("─" * 60)
    print("ILI 범위 요약 (비교)")
    for age in list(DAILY_FILES.keys()) + ['19-49']:
        df = pd.read_csv(OUT_DIR / f'kr_weekly_{age}.csv')
        print(f"  {age:>5s}: ILI min={df['ili'].min():.1f}  max={df['ili'].max():.1f}"
              f"  mean={df['ili'].mean():.1f}")


if __name__ == '__main__':
    main()
