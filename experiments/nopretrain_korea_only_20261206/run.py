"""Korean-only 'no pretraining' ablation: train, lock on validation, evaluate, report."""
import copy
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATCHED = ROOT/'matched_protocol_20261205'
SOURCE = ROOT/'korea_six_models_20261123'
sys.path.insert(0, str(MATCHED))
sys.path.insert(0, str(SOURCE))
from common import KEY, FOLDS, score, ensemble, sha, js, dump, now  # noqa: E402
from plan import candidates, job as make_job  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PY = 'python'  # original server interpreter path removed; uses python from PATH
SEEDS = range(5)
SLOTS = [0, 0, 1, 1]


def korean_candidates():
    """The 8-candidate grid collapses to two distinct settings once source/joint are removed."""
    grid = candidates('PP-Former')
    out = []
    for name in ['c0', 'c4']:
        s = copy.deepcopy(next(c for c in grid if c['candidate'] == name))
        s['source'] = None
        s['joint'] = False
        out.append(s)
    # Check the collapse: every original candidate equals one of these two after removal.
    for c in grid:
        c = dict(c, source=None, joint=False)
        assert any({k: v for k, v in c.items() if k != 'candidate'} ==
                   {k: v for k, v in o.items() if k != 'candidate'} for o in out), c
    return out


def setup():
    hashes = {}
    for p in [SOURCE/'run_job.py', SOURCE/'plan.py', SOURCE/'inputs/kr_weekly_panel.csv',
              SOURCE/'selection_locked.json', MATCHED/'common.py', MATCHED/'report.py',
              MATCHED/'phase_analysis.py', MATCHED/'baseline_predictions.csv',
              MATCHED/'summary/phase_context.csv', HERE/'worker.py', HERE/'run.py']:
        hashes[str(p.relative_to(ROOT))] = sha(p)
    for p in sorted((SOURCE/'source').glob('*.py')):
        hashes[str(p.relative_to(ROOT))] = sha(p)
    if (HERE/'manifest.json').exists():
        assert js(HERE/'manifest.json')['hashes'] == hashes, 'Frozen code/input changed'
    else:
        dump(HERE/'manifest.json', dict(created=now(), hashes=hashes))
    tasks = []
    for spec in korean_candidates():
        for fold in FOLDS:
            for seed in SEEDS:
                j = make_job('PP-Former', fold, spec, seed)
                dump(HERE/'job_specs'/f'{j["id"]}.json', j)
                tasks.append(j)
    (HERE/'logs').mkdir(exist_ok=True)
    return tasks


def gpu_free():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in (l.split(',') for l in out.strip().splitlines())}


def queue(tasks, stage, evaluate=False):
    end = 'evaluation_complete.json' if evaluate else 'complete.json'
    todo = [t for t in tasks if not (HERE/'jobs'/t['id']/end).exists()]
    running = {}
    failures = []
    while todo or running:
        free = gpu_free()
        for slot, gpu in enumerate(SLOTS):
            if slot in running or failures or not todo or free.get(gpu, 0) < 1500:
                continue
            j = todo.pop(0)
            log = (HERE/'logs'/f'{j["id"]}_{stage}.log').open('a')
            cmd = [PY, '-u', str(HERE/'worker.py'), '--job-file', str(HERE/'job_specs'/f'{j["id"]}.json')]
            if evaluate:
                cmd.append('--evaluate')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}
            running[slot] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env), j, log)
            free[gpu] -= 1000
        for slot, (p, j, log) in list(running.items()):
            if p.poll() is None:
                continue
            log.close()
            del running[slot]
            if p.returncode or not (HERE/'jobs'/j['id']/end).exists():
                failures.append(dict(job=j['id'], returncode=p.returncode))
            print('DONE' if not failures or failures[-1]['job'] != j['id'] else 'FAILED', stage, j['id'], flush=True)
        dump(HERE/'status.json', dict(state='failed' if failures else 'running', stage=stage, updated=now(),
             total=len(tasks), completed=sum((HERE/'jobs'/t['id']/end).exists() for t in tasks),
             failures=failures))
        if failures and not running:
            raise RuntimeError(str(failures))
        if todo or running:
            time.sleep(3)


def lock(tasks):
    selections, scored, members_all = [], [], []
    for fold in FOLDS:
        group = [t for t in tasks if t['fold'] == fold]
        cs = sorted({t['spec']['candidate'] for t in group})
        options = [(c, [t for t in group if t['spec']['candidate'] == c]) for c in cs] + [('equal_top2', group)]
        vals = []
        for name, ts in options:
            v = score(ensemble([HERE/'jobs'/t['id']/'validation.csv' for t in ts]))
            vals.append((v, name, ts))
        chosen = min(vals, key=lambda x: (x[0], len(x[2]), x[1]))
        for v, n, ts in vals:
            scored.append(dict(fold=fold, option=n, val_smae=v, selected=n == chosen[1]))
        selections.append(dict(arm='nopretrain_kr', model='PP-Former', fold=fold, choice=chosen[1],
                               val_smae=chosen[0], members=[t['id'] for t in chosen[2]]))
        members_all += [t['id'] for t in chosen[2]]
    pd.DataFrame(scored).to_csv(HERE/'ensemble_validation.csv', index=False)
    tuning = pd.DataFrame([dict(fold=t['fold'], candidate=t['spec']['candidate'], seed=t['seed'],
                                val_smae=js(HERE/'jobs'/t['id']/'complete.json')['val_smae']) for t in tasks])
    tuning.to_csv(HERE/'job_validation.csv', index=False)
    if not (HERE/'selection_locked.json').exists():
        dump(HERE/'selection_locked.json', dict(created=now(), selections=selections,
             evaluation_jobs=members_all, test_scoring_before_lock=False, rule='fold_local_validation_choice'))
    lockd = js(HERE/'selection_locked.json')
    assert lockd['selections'] == json.loads(json.dumps(selections))
    return [t for t in tasks if t['id'] in lockd['evaluation_jobs']]


def main():
    tasks = setup()
    with (HERE/'runner.lock').open('w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue(tasks, 'train')
        ev = lock(tasks)
        queue(ev, 'evaluate', evaluate=True)
    dump(HERE/'status.json', dict(state='training_and_evaluation_complete', updated=now()))
    subprocess.run([PY, str(HERE/'report.py')], check=True, cwd=ROOT)
    print('ALL COMPLETE', flush=True)


if __name__ == '__main__':
    main()
