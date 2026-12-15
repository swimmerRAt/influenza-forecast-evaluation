"""Archive public KMA Seoul daily min/max; never interpolate daily weather."""
import calendar
import hashlib
import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent


def parse(text, year, month):
    tables = [t for t in re.findall(r'<table\b.*?</table>', text, re.S) if '최저기온' in t]
    if len(tables) != 1:
        raise ValueError(f'Expected one weather calendar: {year}-{month}')
    days, rows = None, []
    for tr in re.findall(r'<tr\b.*?</tr>', tables[0], re.S):
        cells = [html.unescape(re.sub('<[^>]*>', ' ', c)).strip()
                 for c in re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>', tr, re.S)]
        if any(re.fullmatch(r'\d+일', c) for c in cells):
            days = [int(c[:-1]) if re.fullmatch(r'\d+일', c) else None for c in cells]
        elif days is not None:
            if len(cells) != len(days):
                raise ValueError('Calendar column mismatch')
            for day, cell in zip(days, cells):
                if day is None:
                    continue
                record = dict(date=f'{year:04d}-{month:02d}-{day:02d}')
                for label, key in [('최저기온', 'min_temp'), ('최고기온', 'max_temp')]:
                    m = re.search(label + r'\s*:\s*([-+]?\d+(?:\.\d+)?)\s*℃', cell)
                    record[key] = float(m[1]) if m else float('nan')
                rows.append(record)
            days = None
    if len(rows) != calendar.monthrange(year, month)[1]:
        raise ValueError(f'Missing calendar days: {year}-{month}: {len(rows)}')
    if len({r['date'] for r in rows}) != len(rows):
        raise ValueError('Duplicate dates')
    return rows


def fetch(ym):
    year, month = ym
    raw = ROOT/'raw_weather'; raw.mkdir(exist_ok=True)
    path = raw/f'asos108_{year}_{month:02d}.html'
    meta = path.with_suffix('.json')
    url = f'https://www.weather.go.kr/w/weather/land/past-obs/obs-by-day.do?stn=108&yy={year}&mm={month}&obs=1'
    if not path.exists():
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=40)
                response.raise_for_status()
                text = response.content.decode('utf-8')
                rows = parse(text, year, month)
                path.write_text(text)
                meta.write_text(json.dumps(dict(url=url, retrieved_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))
                break
            except Exception:
                if attempt == 3: raise
                time.sleep(1 + attempt)
    rows = parse(path.read_text(), year, month)
    info = json.loads(meta.read_text())
    for row in rows:
        row.update(station=108, source_url=url, retrieved_at=info['retrieved_at'], source_sha256=info['sha256'])
    print(f'{year}-{month:02d}: {len(rows)}', flush=True)
    return rows


if __name__ == '__main__':
    months = [(d.year, d.month) for d in pd.date_range('2017-09-01', '2026-01-01', freq='MS')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [r for part in pool.map(fetch, months) for r in part]
    daily = pd.DataFrame(rows).sort_values('date')
    assert not daily.date.duplicated().any()
    assert (daily.min_temp.dropna() >= -40).all() and (daily.max_temp.dropna() <= 50).all()
    valid = daily.min_temp.notna() & daily.max_temp.notna()
    assert (daily.loc[valid, 'min_temp'] <= daily.loc[valid, 'max_temp']).all()
    daily.loc[~valid].to_csv(ROOT/'weather_missing_days.csv', index=False)
    daily.to_csv(ROOT/'asos108_daily.csv', index=False)
    print('COMPLETE', len(daily), daily.date.min(), daily.date.max(), flush=True)
