import requests
import pandas as pd

# 홍콩 날씨 데이터 (Open-Meteo)
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 22.3193,
    "longitude": 114.1694,
    "start_date": "2014-01-01",
    "end_date": "2026-04-30",
    "daily": "temperature_2m_mean,precipitation_sum,relative_humidity_2m_mean",
    "timezone": "Asia/Hong_Kong"
}

response = requests.get(url, params=params)
data = response.json()

# 데이터프레임 변환
df = pd.DataFrame({
    "date": pd.to_datetime(data["daily"]["time"]),
    "temperature": data["daily"]["temperature_2m_mean"],
    "precipitation": data["daily"]["precipitation_sum"],
    "humidity": data["daily"]["relative_humidity_2m_mean"]
})

print(f"총 {len(df)}행")
print(f"기간: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")
print(f"결측값:\n{df.isnull().sum()}")
print()
print(df.head(10))

# 저장
df.to_csv("china_weather.csv", index=False)
print("\n저장 완료: china_weather.csv")