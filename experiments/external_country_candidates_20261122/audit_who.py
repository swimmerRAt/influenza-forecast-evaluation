import csv,json,math
from pathlib import Path
from collections import defaultdict
from datetime import date
root=Path.cwd();out=root/'external_country_candidates_20261122'
rows=list(csv.DictReader((root/'rerun_1011/data/corpus_raw/who_fluid_epi.csv').open()))
d=defaultdict(lambda:defaultdict(set));au=[]
for r in rows:
 if r['AGEGROUP_CODE']!='ALL':continue
 try:n=float(r['ILI_CASE']);yr=int(r['ISO_YEAR']);week=int(r['ISO_WEEK'])
 except:continue
 if not math.isfinite(n) or n<0:continue
 for field,kind in [('ILI_OUTPATIENTS','outpatient'),('ILI_POP_COV','population')]:
  try:den=float(r[field])
  except:continue
  if not math.isfinite(den) or den<=0:continue
  d[r['COUNTRY_AREA_TERRITORY'],kind][yr].add(r['ISO_WEEKSTARTDATE'])
  if r['COUNTRY_CODE']=='AUS' and yr==2026 and kind=='outpatient':au.append({k:r[k] for k in ['COUNTRY_CODE','ISO_WEEKSTARTDATE','ISO_YEAR','ISO_WEEK','AGEGROUP_CODE','ILI_CASE','ILI_OUTPATIENTS']})
summary=[]
for (c,k),ys in d.items():
 if not ys.get(2026):continue
 summary.append(dict(country=c,denominator=k,pre2020=sum(len(ds) for y,ds in ys.items() if y<2020),**{str(y):len(ys.get(y,[])) for y in range(2022,2027)},last=max(ys[2026])))
summary.sort(key=lambda r:(-r['2026'],-r['2025'],r['country']))
for name,rr in [('who_coverage.csv',summary),('australia_2026_raw_evidence.csv',sorted(au,key=lambda r:r['ISO_WEEKSTARTDATE']))]:
 with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
print('AU exact valid rows',len(au),'range',min(r['ISO_WEEKSTARTDATE'] for r in au),max(r['ISO_WEEKSTARTDATE'] for r in au))
for r in summary[:35]:print(r)
