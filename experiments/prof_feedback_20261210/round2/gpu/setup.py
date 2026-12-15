"""Round 2 GPU plan (2026-12-10).
lagw_*  : weather = last completed week (lag map 1,1,1). Full pipeline: all 8 candidates seed0 for every model,
          top-2 (val) x seeds 1-4 added by launch.py; PP-Former all 8 candidates x 5 seeds (also feeds the 2x2 design).
          lagw_korea_only (c0,c4) and lagw_nopretrain_joint (c2,c3,c6,c7) x 5 seeds complete the 2x2 under lagged weather.
d2_korea: paper-locked members (6 models) retrained with ILI and detection rate delayed 2 weeks, weather lag 1.
ext_d1 / ext_d2: external locked members (5 countries x 6 models) retrained with ILI delay 1 (control) / 2.
Completed identical jobs from weather_lag_20261209 are copied (originals untouched)."""
import json, os, shutil, hashlib
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; P = H.parents[2]
K6 = P / 'korea_six_models_20261123'; EX = P / 'external_six_models_20261123'; WL = P / 'weather_lag_20261209'
E4 = P / 'prof_feedback_20261210/exp4'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = [f'korea_six_models_20261123/inputs/{f}' for f in ['kr_weekly_panel.csv', 'pretrain_big.csv', 'pretrain_bignh.csv']] + \
        [f'korea_six_models_20261123/{f}' for f in ['run_job.py', 'source/train.py', 'source/dataset.py', 'source/protocol.py', 'source/models.py']] + \
        ['matched_protocol_20261205/worker.py', 'nopretrain_korea_only_20261206/worker.py', 'external_six_models_20261123/run_job.py'] + \
        [str(p.relative_to(P)) for p in sorted((EX / 'inputs').rglob('*')) if p.is_file()]
json.dump(dict(created='2026-12-10', hashes={f: sha(P / f) for f in files}), open(H / 'manifest.json', 'w'), indent=1)
ARMS = {'lagw_pretrain': ('korea', '1,1,1', K6), 'lagw_korea_only': ('korea_only', '1,1,1', K6),
        'lagw_nopretrain_joint': ('nopretrain_joint', '1,1,1', K6), 'd2_korea': ('korea', '2,2,1', K6),
        'ext_d1': ('external', '1,1,0', EX), 'ext_d2': ('external', '2,2,0', EX)}
COPY = {'lagw_pretrain': WL / 'arms/reference_lag/jobs', 'lagw_korea_only': WL / 'arms/korea_only_lag/jobs'}
MODELS = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
specs = {a: [] for a in ARMS}
for m in MODELS:
    for f in (K6 / 'jobs').glob(f'{m}_F*_c*_s0/complete.json'):
        j = json.loads(f.read_text())['job']
        if m == 'PP-Former':
            for s in range(5): specs['lagw_pretrain'].append({**j, 'id': j['id'][:-1] + str(s), 'seed': s})
        else: specs['lagw_pretrain'].append(j)
for arm, src in [('lagw_korea_only', 'korea_only'), ('lagw_nopretrain_joint', 'nopretrain_joint')]:
    specs[arm] = [json.loads(f.read_text()) for f in sorted((E4 / 'arms' / src / 'job_specs').glob('*.json'))]
sel = json.loads((K6 / 'selection_locked.json').read_text())
specs['d2_korea'] = [json.loads((K6 / 'jobs' / m / 'complete.json').read_text())['job'] for r in sel['selections'] for m in r['members']]
sel = json.loads((EX / 'selection_locked.json').read_text())
ext = [json.loads((EX / 'jobs' / m / 'complete.json').read_text())['job'] for r in sel['selections'] for m in r['members']]
specs['ext_d1'] = ext; specs['ext_d2'] = ext
plan = []
for arm, (engine, lag, base) in ARMS.items():
    d = H / 'arms' / arm; (d / 'jobs').mkdir(parents=True, exist_ok=True); (d / 'job_specs').mkdir(exist_ok=True)
    for l in ['inputs', 'source', 'dependencies', 'vendor']:
        if not (d / l).exists(): os.symlink(base / l, d / l)
    for j in specs[arm]:
        origin = 'new'
        src = COPY.get(arm, Path('/nonexistent')) / j['id']
        if (src / 'complete.json').exists():
            sj = json.loads((src / 'complete.json').read_text())['job']
            if sj == j:
                if not (d / 'jobs' / j['id'] / 'complete.json').exists():
                    shutil.copytree(src, d / 'jobs' / j['id'], dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns('predictions.csv', 'evaluation_complete.json'))
                origin = 'copied'
        (d / 'job_specs' / f"{j['id']}.json").write_text(json.dumps(j))
        plan.append(dict(arm=arm, engine=engine, lag=lag, job=j['id'], model=j['model'], fold=j['fold'],
                         candidate=j['spec']['candidate'], seed=j['seed'], phase=1, origin=origin))
    json.dump(dict(evaluation_jobs=[j['id'] for j in specs[arm]], source='round2; selection uses validation only'),
              open(d / 'selection_locked.json', 'w'), indent=1)
pl = pd.DataFrame(plan); pl.to_csv(H / 'plan.csv', index=False)
print(pl.groupby(['arm', 'origin']).size())
