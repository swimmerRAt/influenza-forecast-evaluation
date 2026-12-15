"""Do the two Korean neural L2 experiments use the same settings?
 A = l1_l2_full_corpus_20261202 (round2 l1l2_ci CIs were computed on this one)
 B = matched_protocol_20261205/arms/l2_p0 (paper Table III: VIII final locked members retrained without delay)
Checks: (1) B members == paper VIII locked members; (2) B job specs == paper job specs except protocol;
(3) B P1b side == paper predictions; (4) A settings vs paper; (5) scores; (6) paired MBB CIs for B (same code as l1l2_ci)."""
import sys, json, torch; from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]; P = R.parent; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, bootlib as BL
REF = P / 'korea_six_models_20261123'; MP = P / 'matched_protocol_20261205'; L = P / 'l1_l2_full_corpus_20261202'
KEY = ['fold', 'age_group', 'horizon', 'date']; MODELS = ['PP-Former', 'PatchTST']
rows = []
ref_sel = {(r['model'], r['fold']): r['members'] for r in json.loads((REF / 'selection_locked.json').read_text())['selections']}
p0_sel = {(r['model'], r['fold']): r['members'] for r in json.loads((MP / 'arms/l2_p0/selection_locked.json').read_text())['selections']}
# (1) members
for k, m in p0_sel.items():
    rows.append(dict(check='members identical to paper VIII', model=k[0], fold=k[1], ok=m == ref_sel[k], detail=len(m)))
# (2) specs: saved job in each model.pt
def job(path):
    s = torch.load(path / 'model.pt', map_location='cpu', weights_only=False); return s['job']
diff_keys = set()
for (mdl, f), mem in p0_sel.items():
    for j in mem:
        a = job(MP / 'arms/l2_p0/jobs' / j); b = job(REF / 'jobs' / j)
        same = a['spec'] == b['spec'] and a.get('seed') == b.get('seed')
        if not same: diff_keys |= {k for k in set(a['spec']) | set(b['spec']) if a['spec'].get(k) != b['spec'].get(k)}
        rows.append(dict(check='spec+seed identical (P0 vs paper)', model=mdl, fold=f, ok=same, detail=j))
print('spec keys that differ:', diff_keys or 'none')
# (3)+(5) ensemble predictions and scores
keys = pd.read_csv(REF / 'summary/fixed_test_keys.csv', parse_dates=['date'])[KEY]
def ens(base, mdl):
    parts = []
    for f in ['F2', 'F3', 'F4', 'F5']:
        ds = [pd.read_csv(base / j / 'predictions.csv', parse_dates=['date', 'origin']) for j in ref_sel[(mdl, f)]]
        a = pd.concat([d[d.split == 'test'] for d in ds])
        parts.append(a.groupby(KEY, as_index=False).agg(origin=('origin', 'first'), y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean')))
    e = keys.merge(pd.concat(parts), on=KEY, how='left', validate='one_to_one'); assert e.y_pred.notna().all(); return e
B = {}
for mdl in MODELS:
    B[(mdl, 'P0')] = ens(MP / 'arms/l2_p0/jobs', mdl); B[(mdl, 'P1b')] = ens(REF / 'jobs', mdl)
    assert np.allclose(B[(mdl, 'P0')].y_true, B[(mdl, 'P1b')].y_true) and np.allclose(B[(mdl, 'P0')].sd, B[(mdl, 'P1b')].sd)
    rows.append(dict(check='P0/P1b same keys, truth, denominator', model=mdl, ok=True, detail=len(keys)))
# A
n = pd.read_csv(L / 'neural_paired_predictions.csv', parse_dates=['date'])
w = pd.DataFrame(keys)
for mdl in MODELS:
    for pc in ['P0', 'P1b']:
        w[f'{mdl}|{pc}'] = (B[(mdl, pc)].y_pred - B[(mdl, pc)].y_true).abs() / B[(mdl, pc)].sd
w['origin'] = B[('PP-Former', 'P0')].origin.values; w['season'] = w.fold
for mdl in MODELS: w[f'delay|{mdl}'] = w[f'{mdl}|P1b'] - w[f'{mdl}|P0']
for mdl in MODELS[1:]: w[f'dd|{mdl}'] = w[f'delay|{mdl}'] - w['delay|PP-Former']
cis = []
for b in [4, 8]:
    ser = {c: (c, None) for c in w.columns if c.startswith(('delay|', 'dd|')) or c.endswith('|P0')}
    dr = BL.boot(w, ser, b, seed=7600 + b)
    for mdl in MODELS:
        est = BL.macro(w, f'delay|{mdl}'); x, cm = dr[f'delay|{mdl}']; r = BL.summarize(f'{mdl}: 1-week delay - no delay', est, x, cm, dict(block_weeks=b))
        rel = 100 * x / dr[f'{mdl}|P0'][0]; r.update(p0=BL.macro(w, f'{mdl}|P0'), p1b=BL.macro(w, f'{mdl}|P1b'), rel_pct=100 * est / BL.macro(w, f'{mdl}|P0'),
                                                       rel_lower95=np.quantile(rel, .025), rel_upper95=np.quantile(rel, .975)); cis.append(r)
    for mdl in MODELS[1:]:
        est = BL.macro(w, f'dd|{mdl}'); x, cm = dr[f'dd|{mdl}']; cis.append(BL.summarize(f'delay effect: {mdl} - PP-Former', est, x, cm, dict(block_weeks=b)))
C = pd.DataFrame(cis); C.to_csv(H / 'matched_l2_intervals.csv', index=False)
# (4) A vs paper: compare A's P1b predictions with the paper's final predictions
for mdl, an in [('PP-Former', 'PP-Former'), ('PatchTST', 'PatchTST variant')]:
    a = n[(n.model == an) & (n.output == 'raw') & (n.protocol == 'P1b_realtime')]
    a = keys.merge(a[KEY + ['y_pred']], on=KEY, how='left')
    d = (a.y_pred.values - B[(mdl, 'P1b')].y_pred.values)
    rows.append(dict(check='A (12-02) 1-week-delay predictions == paper final predictions', model=mdl, ok=bool(np.nanmax(np.abs(d)) < 1e-6), detail=f'max|diff|={np.nanmax(np.abs(d)):.4g}'))
pd.DataFrame(rows).to_csv(H / 'l2_setting_checks.csv', index=False)
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).groupby(['check', 'model']).ok.agg(['sum', 'count']).to_string())
print(pd.DataFrame(rows).query('check.str.startswith("A ")', engine='python').to_string(index=False))
print(C[C.block_weeks == 4].round(4).to_string(index=False))
