"""KDCA 원값 기반 주간 파일 재구성 (2026-10-11, 1012판 재실행).

이전 data/weekly/ 는 일별 선형보간본의 월~일 평균이라 ILI·검출률이 (4·v_k+3·v_{k+1})/7 이었고,
'0-6'은 KDCA '0세', '19-49'는 2025-11-17까지 총 ILI, 2022년은 한 주 늦게 놓이고 53주가 빠져 있었다.
여기서는
  ili            : KDCA 감염병포털 연령 7군 의사환자 분율 원값 (data/kdca/kdca_ili_dev.csv, src/kdca_ili_convert.py)
  detection_rate : WHO FluNet 한국(KDCA 보고) 주별 100·INF_ALL/SPEC_PROCESSED_NB, 같은 주 월요일에 결합
  min/max_temp   : 기상청 ASOS 서울(108) 일별 실측의 월~일 최저·최고 (기존 일별 파일의 기상 열)
보간·평균은 하지 않는다. CUTOFF 이후 행은 만들지 않는다(봉인).
"""
import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
CUTOFF = pd.Timestamp("2026-01-12")
AGES = ["<1", "1-6", "7-12", "13-18", "19-49", "50-64", "65+"]


def flunet_dr(path):
    f = pd.read_csv(path, parse_dates=["ISO_WEEKSTARTDATE"], low_memory=False)
    t = f.groupby("ISO_WEEKSTARTDATE")[["INF_ALL", "SPEC_PROCESSED_NB"]].sum(min_count=1)
    dr = 100 * t.INF_ALL / t.SPEC_PROCESSED_NB.where(t.SPEC_PROCESSED_NB > 0)
    return dr.rename("detection_rate")


def weather(path):
    d = pd.read_csv(path, parse_dates=["date"])[["date", "min_temp", "max_temp"]]
    d["wk"] = d.date - pd.to_timedelta(d.date.dt.dayofweek, unit="D")
    return d.groupby("wk").agg(min_temp=("min_temp", "min"), max_temp=("max_temp", "max"))


def main(flunet_path, weather_daily, out_dir):
    k = pd.read_csv(BASE / "data" / "kdca" / "kdca_ili_dev.csv", parse_dates=["date"])
    k = k[k.date <= CUTOFF]
    dr, wx = flunet_dr(flunet_path), weather(weather_daily)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for a in AGES:
        g = k[k.age_group == a][["date", "ili"]].set_index("date").sort_index()
        g = g.join(dr, how="left").join(wx, how="left").reset_index()
        g.to_csv(out_dir / f"kr_weekly_{a}.csv", index=False)
        print(a, len(g), g.date.min().date(), g.date.max().date(),
              "dr결측", int(g.detection_rate.isna().sum()), "기온결측", int(g.min_temp.isna().sum()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
