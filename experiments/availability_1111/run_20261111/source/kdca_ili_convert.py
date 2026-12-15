"""KDCA 감염병포털 인플루엔자 의사환자 분율(연령 7군, 절기별 JSON) → 주간 long CSV (2026-10-11).

KDCA 주차: 일요일 시작, 1월 1일이 들어 있는 주가 1주(2022년 53주, 2025년 52주로 확인).
날짜 = 그 주 일요일 + 1일(월요일). 원값을 그대로 쓰고 보간·평균하지 않는다.
CUTOFF(2026-01-12) 이후 행은 봉인 파일로만 쓰고 값은 출력하지 않는다.
"""
import json, sys
from pathlib import Path
import datetime as dt
import pandas as pd

CUTOFF = pd.Timestamp("2026-01-12")
AGE = {"0세": "<1", "1-6세": "1-6", "7-12세": "7-12", "13-18세": "13-18",
       "19-49세": "19-49", "50-64세": "50-64", "65세 이상": "65+"}


def week_monday(year, week):
    j1 = dt.date(year, 1, 1)
    sun = j1 - dt.timedelta(days=(j1.weekday() + 1) % 7)   # 1월 1일이 든 주의 일요일
    return pd.Timestamp(sun + dt.timedelta(days=7 * (week - 1) + 1))


def convert(src_dir):
    rows = []
    for f in sorted(Path(src_dir).glob("ili_*.json")):
        s = int(f.stem.split("_")[1])
        v = json.loads(f.read_text())["value"]
        H = [h["TITLE"] for h in v["headerList"]]
        for r in v["data"]:
            for i, h in enumerate(H, 1):
                w = int(h.rstrip("주"))
                y = s if w >= 36 else s + 1
                val = r.get(f"COLUMN{i}")
                rows.append(dict(season=s, age_group=AGE[r["TITLE"]], kdca_year=y, kdca_week=w,
                                 date=week_monday(y, w), ili=pd.to_numeric(val, errors="coerce"),
                                 raw=val))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    src, dev_out, sealed_out = sys.argv[1:4]
    d = convert(src)
    dev, sealed = d[d.date <= CUTOFF], d[d.date > CUTOFF]
    dev.drop(columns="raw").to_csv(dev_out, index=False)
    sealed.drop(columns="raw").to_csv(sealed_out, index=False)
    print("dev rows", len(dev), dev.date.min().date(), dev.date.max().date(), "missing", dev.ili.isna().sum())
    print("sealed rows", len(sealed), "(값 비출력)")
    print("dev 결측 원문 표기:", sorted(dev.raw[dev.ili.isna()].astype(str).unique())[:10])
