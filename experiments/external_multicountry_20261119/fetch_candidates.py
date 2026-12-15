"""Preserve public official candidate data; never overwrite a retrieved vintage."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCES = {
    'swiss_ili.csv': 'https://idd.bag.admin.ch/api/v1/export/latest/INFLUENZA_sentinella/csv',
    'uk_annual_2025_2026.ods': 'https://assets.publishing.service.gov.uk/media/6a15b5dd29bb11891b1cf159/annual-influenza-UK-winter-data-2025-to-2026.ods',
    'uk_annual_2022_2023.ods': 'https://assets.publishing.service.gov.uk/media/665ef8f8d470e3279dd33557/Annual-Influenza-Report-Data-File-2022-2023.ods',
    'uk_weekly_2026_46.ods': 'https://assets.publishing.service.gov.uk/media/6af5973fdec5c44ec17a507a/weekly-influenza-and-COVID-19-report-data-week-46-2026.ods',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'raw')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    for name, url in SOURCES.items():
        destination = args.output / name
        if destination.exists():
            print(f'PRESERVED {name}')
            continue
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'PPFormer-research-data-audit/1.0'})
            with urllib.request.urlopen(req, timeout=45) as response:
                payload = response.read()
                metadata = dict(url=url, final_url=response.url,
                                content_type=response.headers.get('Content-Type'),
                                retrieved_at=datetime.now(timezone.utc).isoformat(),
                                bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            if not payload or payload.lstrip().lower().startswith((b'<!doctype html', b'<html')):
                raise ValueError('Expected data; received empty response or HTML')
            with destination.open('xb') as out:
                out.write(payload)
            destination.with_suffix(destination.suffix + '.metadata.json').write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
            print(f'SAVED {name}: {len(payload)} bytes')
        except Exception as error:
            failures.append(dict(file=name, url=url, error=str(error)))
            print(f'FAILED {name}: {error}')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
