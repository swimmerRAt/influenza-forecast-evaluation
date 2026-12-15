"""Read-only query of Taiwan CDC NIDSS outpatient ILI (NHI) by age, 2016W1 to latest week."""
import sys, json, re, hashlib
from datetime import datetime, timezone
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'validation_1110/external_taiwan_20261110'))
from fetch_taiwan import Form, URL

out = Path(__file__).resolve().parents[1] / 'raw/taiwan_nidss'
out.mkdir(parents=True, exist_ok=True)
s = requests.Session(); r = s.get(URL, timeout=(10, 60)); r.raise_for_status()
form = Form(); form.feed(r.text)
data = [(k, {'pty_y_s': '2016', 'pty_y_e': '2026', 'pty_w_s': '1', 'pty_w_e': '53'}.get(k, v)) for k, v in form.data]
r = s.post(URL, data=data, timeout=(10, 180)); r.raise_for_status()
charts = [json.loads(x) for x in re.findall(r'hcJson\.push\((\{.*?\})\);', r.text)]
(out / 'age_history_charts.json').write_text(json.dumps(charts, ensure_ascii=False))
(out / 'metadata.json').write_text(json.dumps(dict(url=URL, retrieved_at=datetime.now(timezone.utc).isoformat(),
    sha256=hashlib.sha256(r.content).hexdigest(), parameters=[x for x in data if x[0] != '__RequestVerificationToken']),
    ensure_ascii=False, indent=1))
for c in charts:
    print(c['title_text'], c['xAxis_categories'][0], c['xAxis_categories'][-1], [x['name'] for x in c['series']])
