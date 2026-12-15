"""Exp 4 (feedback 11): separate multinational pretraining from joint fine-tuning.
2x2 factorial on the frozen VIII engine, all 8 PP-Former candidates (c0-c7), folds F2-F5, seeds 0-4:
  arm 'pretrain'        : source pretraining + adapt; c0,c1,c4,c5 = Korea-only fine-tune (B), c2,c3,c6,c7 = joint fine-tune (C)
  arm 'nopretrain_joint': no pretraining, joint fine-tune with foreign windows (c2,c3,c6,c7)  (D)
  arm 'korea_only'      : no foreign data anywhere (c0 = pinball family, c4 = mae family)        (A)
Existing completed jobs are copied (originals untouched); only missing seeds are trained."""
import json, os, shutil, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[1]
K6 = P / 'korea_six_models_20261123'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = ['korea_six_models_20261123/inputs/kr_weekly_panel.csv', 'korea_six_models_20261123/inputs/pretrain_big.csv',
         'korea_six_models_20261123/inputs/pretrain_bignh.csv', 'korea_six_models_20261123/run_job.py',
         'korea_six_models_20261123/source/train.py', 'korea_six_models_20261123/source/dataset.py',
         'korea_six_models_20261123/source/protocol.py', 'korea_six_models_20261123/source/models.py',
         'matched_protocol_20261205/worker.py', 'nopretrain_korea_only_20261206/worker.py']
json.dump(dict(created='2026-12-10', hashes={f: sha(P / f) for f in files}), open(H / 'manifest.json', 'w'), indent=1)
spec = {}
for f in (K6 / 'jobs').glob('PP-Former_F2_c*_s0/complete.json'):
    j = json.loads(f.read_text())['job']; spec[j['spec']['candidate']] = j
SRC = {'pretrain': K6, 'nopretrain_joint': P / 'matched_protocol_20261205/arms/nopretrain', 'korea_only': P / 'nopretrain_korea_only_20261206'}
CANDS = {'pretrain': [f'c{i}' for i in range(8)], 'nopretrain_joint': ['c2', 'c3', 'c6', 'c7'], 'korea_only': ['c0', 'c4']}
plan = []
for arm, cands in CANDS.items():
    d = H / 'arms' / arm; (d / 'jobs').mkdir(parents=True, exist_ok=True); (d / 'job_specs').mkdir(exist_ok=True)
    for l in ['inputs', 'source', 'dependencies', 'vendor']:
        if not (d / l).exists(): os.symlink(K6 / l, d / l)
    ids = []
    for c in cands:
        for fold in ['F2', 'F3', 'F4', 'F5']:
            for s in range(5):
                jid = f'PP-Former_{fold}_{c}_s{s}'
                src = SRC[arm] / 'jobs' / jid
                if (src / 'complete.json').exists():
                    job = json.loads((src / 'complete.json').read_text())['job']
                    if not (d / 'jobs' / jid / 'complete.json').exists():
                        shutil.copytree(src, d / 'jobs' / jid, dirs_exist_ok=True,
                                        ignore=shutil.ignore_patterns('predictions.csv', 'evaluation_complete.json'))
                    origin = 'copied'
                else:
                    base = json.loads(json.dumps(spec[c]))
                    base.update(id=jid, fold=fold, seed=s)
                    if arm == 'korea_only': base['spec'].update(source=None, joint=False)
                    job = base; origin = 'new'
                assert job['id'] == jid and job['seed'] == s and job['fold'] == fold
                (d / 'job_specs' / f'{jid}.json').write_text(json.dumps(job))
                ids.append(jid); plan.append(dict(arm=arm, job=jid, origin=origin))
    json.dump(dict(evaluation_jobs=ids, source='pre-registered factorial (no test-based selection)'),
              open(d / 'selection_locked.json', 'w'), indent=1)
import pandas as pd
pl = pd.DataFrame(plan); pl.to_csv(H / 'plan.csv', index=False)
print(pl.groupby(['arm', 'origin']).size())
