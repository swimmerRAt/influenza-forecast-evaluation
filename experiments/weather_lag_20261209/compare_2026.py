"""2026-27 F5 case before/after the weather fix: season-to-date sMAE, Sept-window sMAE, pre-peak error.
paper = forecast_2026_27_20261209/results/korea_retro.csv (locked F5); nolag/lag = results/f5_2026/retro_<cond>_<model>.csv"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; P = H.parent; W = P / 'forecast_2026_27_20261209'
M = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
WK = pd.Timedelta(weeks=1)
src = {'paper': pd.read_csv(W / 'results/korea_retro.csv', parse_dates=['origin', 'date'])}
for c in ['nolag', 'lag']:
    src[c] = pd.concat([pd.read_csv(H / f'results/f5_2026/retro_{c}_{m}.csv', parse_dates=['origin', 'date']) for m in M])
panel = pd.read_csv(W / 'data/kr_weekly_panel_ext.csv', parse_dates=['date'])
y = panel.drop_duplicates(['age_group', 'date']).set_index(['age_group', 'date']).ili
K = ['age_group', 'horizon', 'date']
base = src['paper'][src['paper'].model == 'PP-Former'][K + ['origin', 'y_true', 'sd']]
pers = base.assign(model='Persistence', y_pred=y.reindex(list(zip(base.age_group, base.origin - WK))).to_numpy())

def smae(d):
    return float(((d.y_pred - d.y_true).abs() / d.sd).groupby([d.age_group, d.horizon]).mean().mean())

rows, pp = [], []
obs = base[base.horizon == 1]
obs = obs[obs.date.between('2026-08-31', '2026-10-05')]
peaks = obs.loc[obs.groupby('age_group').y_true.idxmax(), ['age_group', 'date', 'y_true']]
for c, d in src.items():
    for m in M + ['Persistence']:
        x = pers if m == 'Persistence' else d[d.model == m]
        assert len(x) == len(base), (c, m, len(x))
        rows.append(dict(cond=c, model=m, smae_season_to_date=smae(x),
                         smae_aug31_oct5=smae(x[x.date.between('2026-08-31', '2026-10-05')])))
        z = x.merge(peaks.rename(columns={'y_true': 'peak'}), on=['age_group', 'date'])
        z = z.assign(err=(z.y_pred - z.peak).abs() / z.sd, ratio=z.y_pred / z.peak).groupby('horizon')[['err', 'ratio']].mean()
        for h in [1, 2, 3, 4]:
            pp.append(dict(cond=c, model=m, horizon=h, err=z.loc[h, 'err'], ratio=z.loc[h, 'ratio']))
r = pd.DataFrame(rows); pp = pd.DataFrame(pp)
for col in ['smae_season_to_date', 'smae_aug31_oct5']:
    r[f'rank6_{col}'] = r[r.model != 'Persistence'].groupby('cond')[col].rank(method='min')
pp['rank6'] = pp[pp.model != 'Persistence'].groupby(['cond', 'horizon']).err.rank(method='min')
r.to_csv(H / 'results/f5_2026_smae.csv', index=False); pp.to_csv(H / 'results/f5_2026_prepeak.csv', index=False)
pd.set_option('display.width', 250)
print(r.pivot_table(index='model', columns='cond', values=['smae_season_to_date', 'smae_aug31_oct5']).round(3))
print(pp.pivot_table(index='model', columns=['cond', 'horizon'], values='err').round(2))
print(pp[pp.horizon == 1].pivot_table(index='model', columns='cond', values='ratio').round(2))
