"""Parse RCGP ILI (all ages, England) from every archived UKHSA weekly data ODS -> long vintage table.
release_date = date printed in the worksheet subtitle ("Thursday 8 January 2026 week 2 report"); data_through from
"(up to week N data)". Reports without an RCGP ILI worksheet (summer fortnightly issues) contribute nothing."""
import sys, json, re, datetime as dt
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / 'external_multicountry_20261119'))
from prepare_candidates import ods_tables
import pandas as pd
man = json.load(open(H / 'uk_release_manifest.json')); rows = []; reports = []
def monday(y, w):
    try: return dt.date.fromisocalendar(y, w, 1)
    except ValueError: return None
for r in man:
    t = ods_tables(H / 'uk_raw' / r['file'])
    def ok(h):
        hl = h.lower()
        return ('RCGP' in h and 'England' in h and 'consultation' in hl and ('ILI' in h or 'influenza-like' in hl)
                and 'by age' not in hl and 'proportion' not in hl and 'region' not in hl)
    hits = [k for k, x in t.items() if x and ok(x[0][0])]
    rec = dict(file=r['file'], title=r['title'], has_rcgp=bool(hits))
    if not hits: reports.append(rec); continue
    assert len(hits) == 1, hits
    x = t[hits[0]]; sub = next((row[0] for row in x[1:4] if re.search(r'\d{1,2} \w+ \d{4}', row[0])), None)
    if sub:
        rel = dt.datetime.strptime(re.search(r'(\d{1,2} \w+ \d{4})', sub).group(1), '%d %B %Y').date()
    else:
        assert r['title_date'], r; rel = dt.date.fromisoformat(r['title_date']); sub = 'NO SUBTITLE; attachment title date'
    rec.update(release_date=str(rel), subtitle=sub)
    hi = next(i for i, row in enumerate(x) if row[0] in ('Week number', 'Date'))
    head = x[hi]
    if head[0] == 'Date':
        for row in x[hi + 1:]:
            if not row[0] or len(row) < 4 or row[3] in ('', '[z]', '[x]'): continue
            d = None
            for fmt in ('%d %B %Y', '%d-%m-%Y', '%Y-%m-%d', '%d/%m/%Y'):
                try: d = dt.datetime.strptime(row[0][:10] if fmt == '%Y-%m-%d' else row[0], fmt).date(); break
                except ValueError: pass
            assert d is not None and d.weekday() == 0, row
            rows.append(dict(file=r['file'], release_date=rel, date=d, ili=float(row[3]), season_label=row[1]))
    else:
        for j, lab in enumerate(head[1:], 1):
            if not re.match(r'\d{4} to \d{4}', lab or ''): continue
            y0 = int(lab[:4])
            for row in x[hi + 1:]:
                if not row[0].isdigit() or j >= len(row) or row[j] in ('', '[z]', '[x]'): continue
                w = int(row[0]); d = monday(y0 if w >= 27 else y0 + 1, w)
                if d is None: continue
                rows.append(dict(file=r['file'], release_date=rel, date=d, ili=float(row[j]), season_label=lab))
    reports.append(rec)
v = pd.DataFrame(rows); rp = pd.DataFrame(reports)
v.to_csv(H / 'results/uk_vintages.csv', index=False); rp.to_csv(H / 'results/uk_reports.csv', index=False)
print(rp.has_rcgp.value_counts()); print(v.groupby('release_date').date.max().tail(5)); print(len(v))
# duplicates within a report (same date in two season columns) must agree
dup = v.groupby(['file', 'date']).ili.nunique(); print('conflicting dup', (dup > 1).sum())
