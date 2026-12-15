"""Extract the numeric age-specific ILI table, preserving all issue vintages."""
from datetime import date, timedelta
import json
from pathlib import Path
import re
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
AGES={'전체':'all','0세':'<1','1-6세':'1-6','7-12세':'7-12','13-18세':'13-18','19-49세':'19-49','50-64세':'50-64','65세 이상':'65+'}

def extract(record):
    stem=f"{record['year']}w{record['week']:02d}"
    txt=(ROOT/'raw'/f'{stem}.txt').read_text()
    txt=txt.replace('–','-').replace('−','-').replace('～','~')
    # Locate a table containing all seven exact age-group labels.
    start=txt.index('\n구분\n')
    block=txt[start:]
    header=block.split('\n전체\n')[0]
    weeks=[int(x) for x in re.findall(r'(\d+)주',header)]
    assert 4<=len(weeks)<=12,(stem,header)
    # In a combined holiday issue its table can cover the next numbered week.
    latest=record['week']
    assert weeks[-1] in (latest,latest+1),(stem,weeks)
    issue_year=record['year']
    ys=[issue_year if w<=weeks[-1] else issue_year-1 for w in weeks]
    # For issues within a year, larger previous weeks still belong to that year.
    if all(a<b for a,b in zip(weeks,weeks[1:])):ys=[issue_year]*len(weeks)
    rows=[]
    for label,age in AGES.items():
        pattern=r'\n'+re.escape(label)+r'\s*\n((?:\s*\d+(?:\.\d+)?\s*\n){'+str(len(weeks))+'})'
        match=re.search(pattern,block)
        if not match:raise ValueError((stem,label,block[:2000]))
        values=[float(v) for v in re.findall(r'\d+(?:\.\d+)?',match.group(1))]
        assert len(values)==len(weeks)
        for y,w,value in zip(ys,weeks,values):
            monday=date.fromisocalendar(y,w,1)
            rows.append(dict(issue=stem,issue_year=issue_year,issue_week=record['week'],
                epi_year=y,epi_week=w,date=str(monday),observation_start=str(monday-timedelta(days=1)),
                observation_end=str(monday+timedelta(days=5)),age_group=age,ili=value,
                posted_date=record['posted_date'],url=record['url'],pdf_url=record['pdf_url'],
                source_sha256=record['sha256'],pdf_page=txt[:start].count('\f')+1))
    return rows

def main():
    rec=json.loads((ROOT/'release_manifest.json').read_text())
    rows=[]
    for r in rec: rows+=extract(r)
    d=pd.DataFrame(rows)
    assert not d.duplicated(['issue','date','age_group']).any()
    d.to_csv(ROOT/'results/ili_vintages.csv',index=False)
    p=pd.read_csv(ROOT.parent/'availability_1111/run_20261111/inputs/kr_weekly_panel.csv')
    m=d[d.age_group!='all'].merge(p[['date','age_group','ili']],on=['date','age_group'],suffixes=('_release','_snapshot'),validate='many_to_one')
    m['difference']=m.ili_release-m.ili_snapshot
    m.to_csv(ROOT/'results/release_snapshot_comparison.csv',index=False)
    revisions=d.groupby(['date','age_group']).agg(n_issues=('issue','nunique'),n_values=('ili','nunique'),min_value=('ili','min'),max_value=('ili','max')).reset_index()
    revisions.to_csv(ROOT/'results/between_issue_revisions.csv',index=False)
    print(json.dumps(dict(issues=len(rec),rows=len(d),age_week_cells=len(revisions),
        changed_between_issues=int((revisions.n_values>1).sum()),
        release_snapshot_rows=len(m),different_from_snapshot=int((m.difference.abs()>1e-8).sum()),
        max_absolute_difference=float(m.difference.abs().max())),indent=2))

if __name__=='__main__':main()
