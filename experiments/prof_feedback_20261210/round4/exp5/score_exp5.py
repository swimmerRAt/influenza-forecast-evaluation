"""Round 4 / Exp 5 scoring: neural ensembles (paper-locked F4 / UK) + six statistical baselines under each replay arm.
sMAE = macro over (age, horizon) cells within season, then seasons (paper rule); denominators = the paper's training SD.
Paired moving-block bootstrap over forecast origins (bootlib.boot, kind='mbb'), blocks 4 and 8 weeks, 2,000 replicates;
all ages/horizons of an origin move together and every contrast uses the same resampled origins."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL, warnings
warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
OUT = H / 'results'
BASE_ARM = {'B': 'B', 'B_wlag': 'B', 'C': 'C', 'D': 'D', 'C_same': 'C_same', 'D_same': 'D_same', 'D_wlag': 'D',
            'D_dr': 'D', 'D_dr_wlag': 'D', 'D_dr_same': 'D_same'}
SEAS = ['Seasonal Naive', 'Historical Seasonal Mean', 'Seasonal AR']
OTHER = ['Persistence', 'Log-scale AR', 'Analog']
NEURAL = ['PP-Former', 'ModernTCN', 'TimeMixer', 'TimeBridge', 'PatchTST', 'iTransformer']
bp = pd.read_csv(OUT / 'baseline_replay_points.csv.gz', parse_dates=['origin', 'date'])
def run(region, nn, arms, subsets, tag):
    b = bp[bp.region == region]
    parts = [nn[nn.arm.isin(arms)]]
    for a in arms:
        parts.append(b[b.arm == BASE_ARM[a]].assign(arm=a))
    d = pd.concat(parts, ignore_index=True)
    d['ae'] = (d.y_pred - d.y_true).abs() / d.sd
    d['season'] = d.season.astype(str)
    key = ['age_group', 'origin', 'horizon', 'date', 'season']
    n = d.groupby(['arm', 'model']).size(); assert n.nunique() == 1, n
    S = []; C = []
    for sub, mask in subsets:
        dd = d if mask is None else d[mask(d)]
        for (a, m), g in dd.groupby(['arm', 'model']): S.append(dict(region=region, subset=sub, arm=a, model=m, smae=BL.macro(g, 'ae'), n=len(g)))
        w = dd.pivot_table(index=key, columns=['arm', 'model'], values='ae').reset_index()
        w.columns = ['|'.join(c).strip('|') if isinstance(c, tuple) else c for c in w.columns]
        ser = {}
        for a in arms:
            for m in SEAS + OTHER + [x for x in NEURAL if x != 'PP-Former' and f'{a}|{x}' in w]:
                k = f'{a}: PP-Former - {m}'; w[k] = w[f'{a}|PP-Former'] - w[f'{a}|{m}']; ser[k] = (k, None)
        for m in ['PP-Former', 'Seasonal AR', 'Persistence']:
            for a1, a0 in [('D', 'B'), ('D_dr_wlag', 'B'), ('D_dr_wlag', 'B_wlag'), ('D_dr_wlag', 'D_wlag'), ('B_wlag', 'B'), ('D_same', 'B'), ('C', 'B'), ('D', 'C')]:
                if f'{a1}|{m}' in w and f'{a0}|{m}' in w:
                    k = f'{m}: {a1} - {a0}'; w[k] = w[f'{a1}|{m}'] - w[f'{a0}|{m}']; ser[k] = (k, None)
        for blk in [4, 8]:
            dr = BL.boot(w, ser, blk, seed=20261213 + blk)
            for k in ser: C.append(BL.summarize(k, BL.macro(w, k), *dr[k], dict(region=region, subset=sub, block_weeks=blk)))
    S = pd.DataFrame(S); S['rank'] = S.groupby(['subset', 'arm']).smae.rank(method='min').astype(int)
    S.to_csv(OUT / f'{tag}_scores.csv', index=False); C = pd.DataFrame(C); C.to_csv(OUT / f'{tag}_contrasts.csv', index=False)
    d.to_csv(OUT / f'{tag}_scored_points.csv.gz', index=False)
    return S, C
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400); pd.set_option('display.max_columns', 30)
# ---------------- Korea, paper-locked models
e3 = pd.read_csv(R / 'exp3/results/ensemble_predictions.csv', parse_dates=['origin', 'date'])
e4 = pd.read_csv(OUT / 'ensemble_predictions.csv', parse_dates=['origin', 'date'])
G = ['arm', 'model', 'age_group', 'origin', 'horizon', 'date']
for a in ['B', 'D', 'D_wlag']:
    m = e3[e3.arm == a].merge(e4[e4.arm == a], on=G, suffixes=('', '_4')); assert len(m) == 672 * 6
    print(f'check exp3 vs round4 arm {a}: max |diff|/sd =', float(((m.y_pred - m.y_pred_4).abs() / m.sd).max()))
nn = pd.concat([e3[e3.arm.isin(['B', 'C', 'D', 'C_same', 'D_same', 'D_wlag'])], e4[e4.arm.isin(['B_wlag', 'D_dr', 'D_dr_wlag', 'D_dr_same'])]])
nn = nn.drop(columns=['members']).assign(season='F4')
# Persistence from exp3 scoring must equal our baseline Persistence (same information sets)
ex = pd.read_csv(R / 'exp3/results/scored_points.csv', parse_dates=['origin', 'date']); ex = ex[ex.model == 'Persistence']
bk = bp[(bp.region == 'Korea') & (bp.model == 'Persistence')]
m = ex.merge(bk, on=['arm', 'age_group', 'origin', 'horizon'], suffixes=('', '_b'))
print('persistence exp3 vs baseline replay: rows', len(m), 'max diff', float((m.y_pred - m.y_pred_b).abs().max()))
KA = ['B', 'B_wlag', 'C', 'D', 'C_same', 'D_same', 'D_wlag', 'D_dr', 'D_dr_wlag', 'D_dr_same']
S, C = run('Korea', nn, KA, [('all', None)], 'korea')
print(S.pivot(index='model', columns='arm', values='smae')[KA].round(4))
# ---------------- Korea, completed-week-weather retrained models (round2 lagw; weather already from the last completed week)
lw = pd.read_csv(R / 'round2/analysis/results_lagw/ensemble_predictions.csv', parse_dates=['origin', 'date'])
lw = lw[lw.arm.isin(['B', 'D', 'D_dr', 'D_dr_same'])].drop(columns=['members']).assign(season='F4')
S2, C2 = run('Korea', lw, ['B', 'D', 'D_dr', 'D_dr_same'], [('all', None)], 'korea_lagwmodels')
print(S2.pivot(index='model', columns='arm', values='smae').round(4))
# ---------------- England
u = pd.read_csv(R / 'exp3/results/uk_ensemble_predictions.csv', parse_dates=['origin', 'date'])
u = u[u.arm != 'B_check'].drop(columns=['members']).assign(age_group='total')
win = lambda d: d.origin.dt.month.isin([10, 11, 12, 1, 2, 3, 4, 5])
S3, C3 = run('England', u, ['B', 'C', 'D', 'C_same', 'D_same'], [('all origins', None), ('winter origins (Oct-May)', win)], 'england')
print(S3.pivot_table(index=['subset', 'model'], columns='arm', values='smae').round(4))
