"""Fixed 2-week publication delay (ILI and detection rate 2 weeks, weather = last completed week), retrained.
Korea: paper-locked members of 6 models, arm d2_korea, vs the same members retrained with a 1-week delay and the same
       weather input (weather_lag_20261209 reference_lag) -> clean delay effect at fixed configuration.
External (5 regions): locked members retrained with delay 2 (ext_d2) vs delay 1 (ext_d1, same-time control); raw ensemble mean
       (the paper's external metric). Baselines (persistence, AR, seasonal AR, analog, ...) recomputed with the same delays.
Paired MBB CIs (blocks 4/8, 2,000 reps)."""
import sys, json; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL, korea_preds as K
G = R / 'round2/gpu/arms'; OUT = H / 'results'; KEYX = ['age_group', 'horizon', 'date']
EX = P / 'external_six_models_20261123'
def ens(paths):
    a = pd.concat([pd.read_csv(p, parse_dates=['date', 'origin']) for p in paths]); a = a[a.split == 'test']
    a['age_group'] = a.age_group.astype(str)
    assert (a.groupby(KEYX).size() == len(paths)).all()
    e = a.groupby(KEYX, as_index=False).agg(origin=('origin', 'first'), season=('season', 'first') if 'season' in a else ('fold', 'first'),
                                            y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
    return e.assign(ae=(e.y_pred - e.y_true).abs() / e.sd)
bl = {d: pd.read_csv(R / f'round2/baselines/results/baseline_points{"" if d == 1 else "_d2"}.csv.gz', low_memory=False, parse_dates=['date', 'origin']) for d in [1, 2]}
for d in bl.values(): d['age_group'] = d.age_group.astype(str)
BAS = ['Persistence', 'AR (log)', 'Seasonal AR', 'Analog']
levels = []; cis = []
def analyse(region, systems, contrasts, seasoncol):
    base = None
    for n, d in systems.items():
        z = d[KEYX + ['origin', seasoncol, 'ae']].rename(columns={'ae': n, seasoncol: 'season'})
        base = z if base is None else base.merge(z[KEYX + [n]], on=KEYX, validate='one_to_one')
    for n in systems: levels.append(dict(region=region, system=n, smae=BL.macro(base, n), n=len(base)))
    for k, (a, b) in contrasts.items(): base[k] = base[a] - base[b]
    for blk in [4, 8]:
        dr = BL.boot(base, {k: (k, None) for k in contrasts}, blk, seed=3300 + blk)
        for k in contrasts: cis.append(BL.summarize(k, BL.macro(base, k), *dr[k], dict(region=region, block_weeks=blk)))
# ---------- Korea
SEL = K.SEL['reference']; WL = P / 'weather_lag_20261209/arms/reference_lag/jobs'
sy = {}
for m in K.MODELS:
    parts1, parts2 = [], []
    for f in ['F2', 'F3', 'F4', 'F5']:
        mem = next(r['members'] for r in SEL if r['model'] == m and r['fold'] == f)
        parts1.append(ens([WL / j / 'predictions.csv' for j in mem]).assign(fold=f))
        parts2.append(ens([G / 'd2_korea/jobs' / j / 'predictions.csv' for j in mem]).assign(fold=f))
    sy[f'{m}|d1'] = pd.concat(parts1); sy[f'{m}|d2'] = pd.concat(parts2)
kk = K.keys.assign(age_group=K.keys.age_group.astype(str))[KEYX]
# delay 2 loses the first test origin of each fold (needs one more observed week); compare on the common key set (inner joins in analyse)
for k in list(sy): sy[k] = kk.merge(sy[k], on=KEYX, how='inner', validate='one_to_one'); assert sy[k].ae.notna().all(), k
print('Korea keys per system:', {k: len(v) for k, v in sy.items()})
for b in BAS:
    for d in [1, 2]:
        x = bl[d][(bl[d].region == 'Korea') & (bl[d].method == b)]; sy[f'{b}|d{d}'] = kk.merge(x, on=KEYX, validate='one_to_one').assign(fold=lambda v: v.fold)
con = {f'{m}: d2 - d1': (f'{m}|d2', f'{m}|d1') for m in K.MODELS + BAS}
con.update({f'd2: PP-Former - {m}': ('PP-Former|d2', f'{m}|d2') for m in K.MODELS[1:] + BAS})
con.update({f'd1: PP-Former - {m}': ('PP-Former|d1', f'{m}|d1') for m in BAS})
analyse('Korea', sy, con, 'fold')
# ---------- external
esel = json.loads((EX / 'selection_locked.json').read_text())['selections']
for code in ['TW', 'CH', 'UK', 'FR', 'PT']:
    sy = {}
    for m in K.MODELS:
        mem = next(r['members'] for r in esel if r['model'] == m and r['fold'] == code)
        sy[f'{m}|paper'] = ens([EX / 'jobs' / j / 'predictions.csv' for j in mem])
        sy[f'{m}|d1'] = ens([G / 'ext_d1/jobs' / j / 'predictions.csv' for j in mem])
        sy[f'{m}|d2'] = ens([G / 'ext_d2/jobs' / j / 'predictions.csv' for j in mem])
    for b in BAS:
        for d in [1, 2]:
            sy[f'{b}|d{d}'] = bl[d][(bl[d].region == code) & (bl[d].method == b)].copy()
    con = {f'{m}: d2 - d1': (f'{m}|d2', f'{m}|d1') for m in K.MODELS + BAS}
    con.update({f'{m}: retrain d1 - paper': (f'{m}|d1', f'{m}|paper') for m in ['PP-Former']})
    con.update({f'd2: PP-Former - {m}': ('PP-Former|d2', f'{m}|d2') for m in K.MODELS[1:] + BAS})
    con.update({f'd1: PP-Former - {m}': ('PP-Former|d1', f'{m}|d1') for m in BAS})
    analyse(code, sy, con, 'season')
Lv = pd.DataFrame(levels); Ci = pd.DataFrame(cis)
Lv.to_csv(OUT / 'delay2_smae.csv', index=False); Ci.to_csv(OUT / 'delay2_contrasts.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
Lv['sys'] = Lv.system.str.split('|').str[0]; Lv['cond'] = Lv.system.str.split('|').str[1]
print(Lv.pivot_table(index=['sys'], columns=['region', 'cond'], values='smae').round(4).to_string())
print(Ci[Ci.block_weeks == 4][['region', 'contrast', 'estimate', 'lower95', 'upper95', 'ci_excludes_0']].round(4).to_string(index=False))
