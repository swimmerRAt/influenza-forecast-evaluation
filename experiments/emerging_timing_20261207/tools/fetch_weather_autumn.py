"""Seoul ASOS 108 daily min/max for Aug-Nov 2005-2026 (reuses the main study's KMA parser)."""
import sys, json, hashlib, time
from datetime import datetime
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'availability_1111'))
from fetch_weather import parse
raw = ROOT / 'raw/kma_asos108'; raw.mkdir(parents=True, exist_ok=True)
rows = []
for y in range(2005, 2027):
    for m in (8, 9, 10, 11):
        p = raw / f'asos108_{y}_{m:02d}.html'
        url = f'https://www.weather.go.kr/w/weather/land/past-obs/obs-by-day.do?stn=108&yy={y}&mm={m}&obs=1'
        if not p.exists():
            r = requests.get(url, timeout=40); r.raise_for_status(); p.write_bytes(r.content); time.sleep(0.5)
        for row in parse(p.read_bytes().decode('utf-8'), y, m):
            rows.append(row | dict(source_url=url))
d = pd.DataFrame(rows); d.to_csv(ROOT / 'data/seoul_asos108_aug_nov.csv', index=False)
print(len(d), d.date.min(), d.date.max(), d.min_temp.isna().sum())
