"""Download public KDCA bulletin records and their original PDF attachments."""
import concurrent.futures as cf
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request
import urllib.parse

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'raw'
BASE='https://dportal.kdca.go.kr'

def fetch(url,path):
    if path.exists(): return path.read_bytes()
    for trial in range(4):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (academic archive verification)'})
            with urllib.request.urlopen(req,timeout=90) as r: data=r.read()
            path.write_bytes(data)
            return data
        except Exception:
            if trial==3: raise
            time.sleep(1+trial)

def one(item):
    year,week,url,title=item
    stem=f'{year}w{week:02d}'
    page=fetch(url,RAW/f'{stem}.html').decode('utf-8')
    posted=re.search(r'등록일시\s*:\s*(\d{4}-\d{2}-\d{2})',page).group(1)
    links=re.findall(r'<a[^>]*href="([^"]*ND_fileDownload[^\"]+)"[^>]*>(.*?)</a>',page,re.S)
    files=[(html.unescape(x),re.sub('<[^>]+>','',t).strip()) for x,t in links if '.pdf' in t.lower()]
    if len(files)!=1: raise ValueError((stem,files))
    pdf_url=urllib.parse.urljoin(BASE,files[0][0])
    pdf=fetch(pdf_url,RAW/f'{stem}.pdf')
    if not pdf.startswith(b'%PDF'): raise ValueError(stem)
    textpath=RAW/f'{stem}.txt'
    if not textpath.exists():
        subprocess.run(['mutool','draw','-F','txt','-o',str(textpath),str(RAW/f'{stem}.pdf'),'1-5'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    record=dict(year=year,week=week,title=title,posted_date=posted,url=url,pdf_url=pdf_url,
        filename=files[0][1],sha256=hashlib.sha256(pdf).hexdigest(),bytes=len(pdf),
        retrieved_utc=datetime.now(timezone.utc).isoformat(),first_release_immutability_verified=False)
    (RAW/f'{stem}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print('SAVED',stem,posted,len(pdf),flush=True)
    return record

def main():
    items={}
    for year in (2024,2025):
        for p in (1,2,3):
            params=urllib.parse.urlencode(dict(q_bbsSn=1010,q_clsfNo=2,q_searchVal=year,q_rowPerPage=100,q_currPage=p))
            url=BASE+'/pot/bbs/BD_selectBbsList.do?'+params
            content=fetch(url,RAW/f'list_{year}_{p}.html').decode('utf-8')
            for href,title in re.findall(r'<a[^>]*href="([^"]*BD_selectBbs\.do\?[^"]+)"[^>]*>(.*?)</a>',content,re.S):
                title=html.unescape(re.sub('<[^>]+>','',title).strip())
                match=re.search(r'(202[45])년.*감염병\s*표본감시\s*주간소식지\s*(\d+)주',title)
                if not match: continue
                y,w=map(int,match.groups())
                if (y==2024 and w>=24) or (y==2025 and w<=15):
                    items[y,w]=(y,w,urllib.parse.urljoin(BASE,html.unescape(href)),title)
            if year==2024: break
    (ROOT/'source_listing.json').write_text(json.dumps(list(items.values()),ensure_ascii=False,indent=2))
    print('FOUND',len(items),'issues',sorted(items),flush=True)
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        records=list(ex.map(one,[items[k] for k in sorted(items)]))
    (ROOT/'release_manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
