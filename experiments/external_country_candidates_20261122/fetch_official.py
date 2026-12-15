from pathlib import Path
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
import json,hashlib
out=Path('external_country_candidates_20261122/raw');out.mkdir(exist_ok=True)
urls={
'france_ili.csv':'https://www.sentiweb.fr/api/v1/datasets/rest/dataset?id=inc-3-PAY&span=all&$format=csv',
'portugal_daily.csv':'https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets/atendimentos-nos-csp-gripe/exports/csv?lang=en&timezone=UTC&use_labels=false&delimiter=%2C',
'hongkong_2026.html':'https://www.chp.gov.hk/en/statistics/data/10/26/44/292/7105.html?f=486',
'canada_explore.html':'https://health-infobase.canada.ca/respiratory-virus-surveillance/explore.html'}
def fetch(pair):
 name,url=pair
 try:
  with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25) as r:b=r.read();ct=r.headers.get('Content-Type');final=r.url
  (out/name).write_bytes(b)
  meta=dict(url=url,final_url=final,content_type=ct,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),checked_date='2026-11-22')
  (out/(name+'.metadata.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2));return name,meta
 except Exception as e:return name,{'url':url,'error':str(e)}
with ThreadPoolExecutor(max_workers=4) as ex:
 results=dict(ex.map(fetch,urls.items()))
(out/'fetch_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));print(json.dumps(results,indent=2))
