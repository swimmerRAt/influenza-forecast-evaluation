import sys; from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
import pandas as pd, bootlib as BL
d=pd.read_csv(H/'exp3/results/scored_points.csv',parse_dates=['origin','date'])
wide=d.pivot_table(index=['age_group','origin','horizon','date','season'],columns=['arm','model'],values='ae').reset_index()
wide.columns=['_'.join(c).strip('_') if isinstance(c,tuple) else c for c in wide.columns]
others=['ModernTCN','TimeMixer','PatchTST','TimeBridge','iTransformer','Persistence']
rows=[]
for block in [4,8]:
    series={}
    for arm in ['B','D','D_same']:
        for m in others:
            k=f'{arm}: PP-Former - {m}'; wide[k]=wide[f'{arm}_PP-Former']-wide[f'{arm}_{m}']; series[k]=(k,None)
    for a,b in [('D','B'),('D_same','B')]:
        k=f'PP-Former: {a} - {b}'; wide[k]=wide[f'{a}_PP-Former']-wide[f'{b}_PP-Former']; series[k]=(k,None)
    dr=BL.boot(wide,series,block,seed=20261210+block)
    for k in series: rows.append(BL.summarize(k,BL.macro(wide,k),*dr[k],dict(block_weeks=block)))
ci=pd.DataFrame(rows)
ci.to_csv(H/'exp3/results/korea_contrasts_pp_vs_others.csv',index=False)
pd.set_option('display.width',200)
print(ci[['contrast','block_weeks','estimate','lower95','upper95','ci_excludes_0']].round(4).to_string(index=False))
