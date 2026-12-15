"""Score infer_shift outputs: past 4 seasons (4,690 fixed keys) and 2026-27 F5 case, paper vs shift."""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; P = H.parent
M = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
d = pd.concat([pd.read_csv(H / f'results/infer_shift/{m}.csv', parse_dates=['date']) for m in M])
d['ae'] = (d.y_pred - d.y_true).abs() / d.sd
keys = pd.read_csv(P / 'korea_six_models_20261123/summary/fixed_test_keys.csv', parse_dates=['date'])[['fold', 'age_group', 'horizon', 'date']]
past = keys.merge(d[d.fold != '2026-27'], on=['fold', 'age_group', 'horizon', 'date'], validate='one_to_many')
assert (past.groupby(['model', 'cond']).size() == 4690).all()
macro = lambda x: x.groupby(['fold', 'age_group', 'horizon']).ae.mean().groupby('fold').mean().mean()
cell = lambda x: x.groupby(['age_group', 'horizon']).ae.mean().mean()
cur = d[d.fold == '2026-27']
rows = []
for (m, c), g in past.groupby(['model', 'cond']):
    k = cur[(cur.model == m) & (cur.cond == c)]
    rows.append(dict(model=m, cond=c, past4=macro(g), **{f'past4_h{h}': macro(g[g.horizon == h]) for h in [1, 2, 3, 4]},
                     s2026_to_date=cell(k), s2026_aug31_oct5=cell(k[k.date.between('2026-08-31', '2026-10-05')])))
ov = pd.DataFrame(rows)
# pre-peak (past: fold x age peaks among keyed h=1 targets; 2026: Aug31-Oct5 window)
def prepeak(x, win=None):
    o = x[(x.horizon == 1)]
    if win: o = o[o.date.between(*win)]
    pk = o.loc[o.groupby(['fold', 'age_group']).y_true.idxmax(), ['fold', 'age_group', 'date', 'y_true']].rename(columns={'y_true': 'peak'})
    z = x.merge(pk, on=['fold', 'age_group', 'date'])
    z = z.assign(err=(z.y_pred - z.peak).abs() / z.sd, ratio=z.y_pred / z.peak)
    return z.groupby('horizon')[['err', 'ratio']].mean()
pp = []
for (m, c), g in past.groupby(['model', 'cond']):
    for lab, x, w in [('past4', g, None), ('2026-27', cur[(cur.model == m) & (cur.cond == c)], ('2026-08-31', '2026-10-05'))]:
        r = prepeak(x, w)
        for h in [1, 2, 3, 4]:
            pp.append(dict(model=m, cond=c, period=lab, horizon=h, err=r.loc[h, 'err'], ratio=r.loc[h, 'ratio']))
pp = pd.DataFrame(pp)
ov.to_csv(H / 'results/infer_shift_smae.csv', index=False); pp.to_csv(H / 'results/infer_shift_prepeak.csv', index=False)
pd.set_option('display.width', 250)
t = ov.pivot_table(index='model', columns='cond', values=['past4', 's2026_to_date', 's2026_aug31_oct5'])
for v in ['past4', 's2026_to_date', 's2026_aug31_oct5']:
    t[(v, 'diff')] = t[(v, 'shift')] - t[(v, 'paper')]; t[(v, 'rank_paper')] = t[(v, 'paper')].rank(); t[(v, 'rank_shift')] = t[(v, 'shift')].rank()
print(t.sort_index(axis=1).round(4).to_string())
print(ov[ov.model == 'PP-Former'].round(4).to_string(index=False))
print(pp.pivot_table(index=['period', 'model'], columns=['cond', 'horizon'], values='err').round(2).to_string())
print(pp[pp.horizon == 1].pivot_table(index=['period', 'model'], columns='cond', values='ratio').round(2).to_string())
