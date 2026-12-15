# import pandas as pd

# # 데이터 로드
# df = pd.read_csv('flux_china_data.csv')

# # date, detection_rate, ili 추출
# result = pd.DataFrame({
#     'date': pd.to_datetime(df['From'], dayfirst=True),
#     'detection_rate': df['AandB_proportion'],
#     'ili': df['ILI_PMP']
# })

# # 날짜 기준 정렬
# result = result.sort_values('date').reset_index(drop=True)

# print(f"총 {len(result)}행")
# print(f"기간: {result['date'].iloc[0].date()} ~ {result['date'].iloc[-1].date()}")
# print(f"detection_rate 결측값: {result['detection_rate'].isnull().sum()}행")
# print(f"ili 결측값: {result['ili'].isnull().sum()}행")
# print()
# print(result.head(10))

# # 저장
# result.to_csv('china_data.csv', index=False)
# print("\n저장 완료: china_data.csv")

import pandas as pd

# 데이터 로드
china = pd.read_csv('china_data.csv', parse_dates=['date'])
weather = pd.read_csv('china_weather.csv', parse_dates=['date'])

# china_data의 각 날짜를 주 시작일로 보고, 해당 주(7일) 평균 온도 계산
def weekly_avg_temp(week_start, weather_df):
    mask = (weather_df['date'] >= week_start) & (weather_df['date'] < week_start + pd.Timedelta(days=7))
    temps = weather_df.loc[mask, 'temperature']
    return temps.mean() if len(temps) > 0 else float('nan')

china['temperature'] = china['date'].apply(lambda d: weekly_avg_temp(d, weather))

print(f"총 {len(china)}행")
print(f"temperature 결측값: {china['temperature'].isnull().sum()}행")
print(china.head(10))

# 저장
china.to_csv('china_data.csv', index=False)
print("\n저장 완료: china_data.csv")
