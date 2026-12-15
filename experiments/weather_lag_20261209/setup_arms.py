import json, hashlib, os
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = ['korea_six_models_20261123/inputs/kr_weekly_panel.csv', 'korea_six_models_20261123/inputs/pretrain_big.csv',
         'korea_six_models_20261123/inputs/pretrain_bignh.csv', 'korea_six_models_20261123/run_job.py',
         'korea_six_models_20261123/source/train.py', 'korea_six_models_20261123/source/dataset.py',
         'korea_six_models_20261123/source/protocol.py', 'korea_six_models_20261123/source/models.py',
         'matched_protocol_20261205/worker.py', 'nopretrain_korea_only_20261206/worker.py']
json.dump(dict(created='2026-12-09', hashes={f: sha(P / f) for f in files}), open(H / 'manifest.json', 'w'), indent=1)
arms = {}
sel = json.load(open(P / 'korea_six_models_20261123/selection_locked.json'))
arms['reference'] = [json.load(open(P / f'korea_six_models_20261123/jobs/{m}/complete.json'))['job']
                     for row in sel['selections'] for m in row['members']]
for arm, src in [('nopeak', P / 'matched_protocol_20261205/arms/nopeak'), ('korea_only', P / 'nopretrain_korea_only_20261206')]:
    lock = json.load(open(src / 'selection_locked.json'))
    rows = lock['selections'] if isinstance(lock, dict) else lock
    arms[arm] = [json.load(open(src / f'jobs/{m}/complete.json'))['job'] for row in rows for m in row['members']]
for arm, jobs in arms.items():
    d = H / 'arms' / arm; (d / 'job_specs').mkdir(parents=True, exist_ok=True)
    for l in ['inputs', 'source', 'dependencies', 'vendor']:
        if not (d / l).exists(): os.symlink(P / 'korea_six_models_20261123' / l, d / l)
    for j in jobs: (d / 'job_specs' / f"{j['id']}.json").write_text(json.dumps(j))
    json.dump(dict(evaluation_jobs=[j['id'] for j in jobs], source='locked selections of the paper run'),
              open(d / 'selection_locked.json', 'w'), indent=1)
    print(arm, len(jobs))
