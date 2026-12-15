"""Score baselines against the 6 neural models (paper predictions) per region; paired MBB CIs (blocks 4/8, 2,000 reps).
Korea: 4,690 keys, seasons F2-F5, also by epidemic phase (q=0.50). External: 2 test seasons per region."""
import sys; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL, korea_preds as K
OUT = H / 'results'
b = pd.read_csv(OUT / 'baseline_points.csv.gz', low_memory=False, parse_dates=['date', 'origin'])
b['age_group'] = b.age_group.astype(str)
KEYX = ['age_group', 'horizon', 'date']
frames = {}
# Korea neural
for m in K.MODELS:
    d = K.system('reference', m); frames[('Korea', m)] = d.assign(age_group=d.age_group.astype(str))
ext = pd.read_csv(P / 'external_six_models_20261123/summary/test_predictions.csv', parse_dates=['date', 'origin'])
ext['age_group'] = ext.age_group.astype(str)
for (c, m), g in ext.groupby(['fold', 'model']): frames[(c, m)] = g.assign(ae=(g.y_pred - g.y_true).abs() / g.sd)
for (r, m), g in b.groupby(['region', 'method']): frames[(r, m)] = g
REG = ['Korea', 'TW', 'CH', 'UK', 'FR', 'PT']; NEU = K.MODELS; BAS = sorted(b.method.unique())
ph = K.phases()[K.KEY + ['phase_0.50']]; ph['age_group'] = ph.age_group.astype(str)
lv = []; ci = []
for r in REG:
    base = None
    for m in NEU + BAS:
        g = frames[(r, m)].copy(); g['season'] = g.fold if r == 'Korea' else g.season
        z = g[KEYX + ['season', 'origin', 'ae']].rename(columns={'ae': m})
        base = z if base is None else base.merge(z[KEYX + [m]], on=KEYX, validate='one_to_one')
    if r == 'Korea': assert len(base) == 4690; base = base.merge(ph.drop(columns=['fold', 'split']), on=KEYX, how='left')
    sc = {m: BL.macro(base, m) for m in NEU + BAS}
    rk = pd.Series(sc).rank()
    for m in NEU + BAS:
        row = dict(region=r, method=m, kind='neural' if m in NEU else 'baseline', smae=sc[m], rank=int(rk[m]))
        if r == 'Korea':
            for p in ['rising', 'stable', 'falling']: row[p] = BL.macro(base[base['phase_0.50'] == p], m)
        lv.append(row)
    for ref in ['PP-Former']:
        for m in BAS: base[f'{ref}-{m}'] = base[ref] - base[m]
    for blk in [4, 8]:
        ser = {}
        for ref in ['PP-Former']:
            for m in BAS:
                ser[f'{ref}-{m}|all'] = (f'{ref}-{m}', None)
                if r == 'Korea': ser[f'{ref}-{m}|rising'] = (f'{ref}-{m}', base['phase_0.50'].eq('rising'))
        dr = BL.boot(base, ser, blk, seed=9100 + blk + 13 * REG.index(r))
        for k, (col, mk) in ser.items():
            est = BL.macro(base if mk is None else base[mk], col)
            ci.append(BL.summarize(col, est, *dr[k], dict(region=r, phase=k.split('|')[1], block_weeks=blk)))
L = pd.DataFrame(lv); C = pd.DataFrame(ci)
L.to_csv(OUT / 'smae_by_region.csv', index=False); C.to_csv(OUT / 'contrasts.csv', index=False)
pd.set_option('display.width', 250)
print(L.pivot(index='method', columns='region', values='smae')[REG].round(4).sort_values('Korea'))
print(L[L.region == 'Korea'][['method', 'smae', 'rising', 'stable', 'falling']].round(4).to_string(index=False))
print(C[(C.block_weeks == 4)][['region', 'phase', 'contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
