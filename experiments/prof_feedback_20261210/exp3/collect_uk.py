"""Download every weekly UKHSA 'surveillance data' ODS (2024-25, 2025-26, 2026-27 season pages) with metadata."""
import json, re, hashlib, urllib.request, datetime as dt
from pathlib import Path
H = Path(__file__).resolve().parent; R = H / 'uk_raw'
rows = []
for s in ['2023-to-2024', '2024-to-2025', '2025-to-2026', '2026-to-2027']:
    url = f'https://www.gov.uk/api/content/government/statistics/national-flu-and-covid-19-surveillance-reports-{s}-season'
    d = json.load(urllib.request.urlopen(url, timeout=60))
    for a in d['details']['attachments']:
        t = a.get('title', ''); u = a.get('url', '')
        if not u.endswith('.ods') or 'surveillance data' not in t.lower(): continue
        m = re.search(r'(\d{1,2} \w+ \d{4})', t)
        rows.append(dict(season_page=s, title=t, url=u, title_date=str(dt.datetime.strptime(m.group(1), '%d %B %Y').date()) if m else None,
                         page_public_updated_at=d.get('public_updated_at')))
for r in rows:
    f = R / r['url'].split('/')[-1]
    if not f.exists():
        req = urllib.request.Request(r['url'], headers={'User-Agent': 'research-data-client'})
        f.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    r['file'] = f.name; r['sha256'] = hashlib.sha256(f.read_bytes()).hexdigest(); r['bytes'] = f.stat().st_size
    r['retrieved_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
json.dump(rows, open(H / 'uk_release_manifest.json', 'w'), indent=1)
print(len(rows), sum(r['title_date'] is None for r in rows))
