"""Resumable GPU queue for the strict chronological re-evaluation: tune (seed 0) -> top-2 seeds 1-4 -> validation-only lock
-> locked evaluation. Same budget and selection rule as korea_six_models_20261123/launch.py. Never touches other users'
processes. A job is retried up to twice; a third failure stops new launches.  Usage: launch.py --slots 0,0,1,1,..."""
import argparse, datetime, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent; K6 = ROOT.parent / 'korea_six_models_20261123'
sys.path.insert(0, str(K6))
from plan import MODELS, FOLDS, SEEDS, tuning_jobs, job
PY = 'python'  # original server interpreter path removed; uses python from PATH
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
def atomic(path, obj):
    p = Path(path); t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str)); t.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(timespec='seconds')
def freeze():
    path = ROOT / 'manifest.json'
    files = ['engine.py', 'launch.py', 'PROTOCOL_KO.md']
    if path.exists():
        old = json.loads(path.read_text())
        for k, v in old['hashes'].items():
            if sha(ROOT / k) != v: raise RuntimeError(f'Frozen file changed: {k}')
        return old
    d = dict(created=now(), k6_manifest_sha256=sha(K6 / 'manifest.json'), models=MODELS, folds=FOLDS, seeds=SEEDS,
             tuning_jobs=tuning_jobs(), hashes={f: sha(ROOT / f) for f in files})
    atomic(path, d); return d
def gpu_free():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(l.split(',')[0]): int(l.split(',')[1]) for l in out.strip().splitlines()}
def queue(jobs, stage, slots, evaluate=False):
    comp = 'evaluation_complete.json' if evaluate else 'complete.json'
    todo = [j for j in jobs if not (ROOT / 'jobs' / j['id'] / comp).exists()]
    running = {}; tries = {}; failures = []; started = now()
    while todo or running:
        free = gpu_free()
        for s, gpu in enumerate(slots):
            if failures or s in running or not todo or free.get(gpu, 0) < 3072: continue
            j = todo.pop(0); log = (ROOT / 'logs' / f"{j['id']}{'_eval' if evaluate else ''}.log").open('a')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1', 'MPLCONFIGDIR': '/tmp/claude-1001/mpl'}
            cmd = [PY, str(ROOT / 'engine.py'), '--job', json.dumps(j)] + (['--evaluate'] if evaluate else [])
            running[s] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT.parent), j, log)
            free[gpu] -= 1536
        for s, (p, j, log) in list(running.items()):
            rc = p.poll()
            if rc is None: continue
            log.close(); del running[s]
            if rc or not (ROOT / 'jobs' / j['id'] / comp).exists():
                tries[j['id']] = tries.get(j['id'], 0) + 1
                if tries[j['id']] <= 2: todo.append(j); print('RETRY', j['id'], rc, flush=True)
                else: failures.append(dict(job=j['id'], returncode=rc)); print('FAILED', j['id'], rc, flush=True)
        done = sum((ROOT / 'jobs' / j['id'] / comp).exists() for j in jobs)
        atomic(ROOT / 'status.json', dict(state='stopping_after_failure' if failures else 'running', stage=stage, started=started,
               updated=now(), total=len(jobs), completed=done, pending=len(todo), running=[j['id'] for _, j, _ in running.values()],
               failures=failures, retries=tries))
        if failures and not running: raise RuntimeError(f'Queue stopped: {failures}')
        if todo or running: time.sleep(5)
def val_ensemble(js):
    ds = [pd.read_csv(ROOT / 'jobs' / j['id'] / 'validation.csv') for j in js]
    first = ds[0].sort_values(KEY).reset_index(drop=True)
    for d in ds:
        d = d.sort_values(KEY).reset_index(drop=True); pd.testing.assert_frame_equal(d[KEY], first[KEY])
    e = pd.concat(ds).groupby(KEY, as_index=False).agg(y_true=('y_true', 'first'), sd=('sd', 'first'), y_pred=('y_pred', 'mean'))
    return float(e.assign(ae=(e.y_pred - e.y_true).abs() / e.sd).groupby(['age_group', 'horizon']).ae.mean().mean())
def vs(j): return json.loads((ROOT / 'jobs' / j['id'] / 'complete.json').read_text())['val_smae']
def shortlist(tuning):
    sel = []; rank = []
    for m in MODELS:
        for f in FOLDS:
            g = sorted([j for j in tuning if j['model'] == m and j['fold'] == f], key=lambda j: (vs(j), j['id']))
            for r, j in enumerate(g): rank.append(dict(model=m, fold=f, candidate=j['spec']['candidate'], rank=r + 1, val_smae=vs(j), replicate=r < 2))
            sel += [job(m, f, j['spec'], s) for j in g[:2] for s in SEEDS]
    pd.DataFrame(rank).to_csv(ROOT / 'tuning_ranking.csv', index=False); atomic(ROOT / 'shortlist.json', dict(created=now(), jobs=sel))
    return sel
def lock(finals):
    sels = []; scores = []; ev = []
    for m in MODELS:
        for f in FOLDS:
            g = [j for j in finals if j['model'] == m and j['fold'] == f]
            cs = sorted(set(j['spec']['candidate'] for j in g))
            opts = [(c, [j for j in g if j['spec']['candidate'] == c]) for c in cs] + [('equal_top2', g)]
            sc = [(val_ensemble(js), n, js) for n, js in opts]
            best = min(sc, key=lambda v: (v[0], len(v[2]), v[1]))
            for v, n, js in sc: scores.append(dict(model=m, fold=f, option=n, members=len(js), val_smae=v, selected=n == best[1]))
            sels.append(dict(model=m, fold=f, choice=best[1], val_smae=best[0], members=[j['id'] for j in best[2]]))
            ev += g
    pd.DataFrame(scores).to_csv(ROOT / 'validation_ensemble_selection.csv', index=False)
    atomic(ROOT / 'selection_locked.json', dict(created=now(), selections=sels, evaluation_jobs=[j['id'] for j in ev], test_scoring_before_lock=False))
    return ev
def main():
    a = argparse.ArgumentParser(); a.add_argument('--slots', required=True); a = a.parse_args()
    with (ROOT / 'queue.lock').open('w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        man = freeze(); slots = [int(x) for x in a.slots.split(',')]
        queue(man['tuning_jobs'], 'tuning_seed0', slots)
        finals = shortlist(man['tuning_jobs'])
        queue(finals, 'top2_seeds', slots)
        ev = json.loads((ROOT / 'selection_locked.json').read_text())['evaluation_jobs'] if (ROOT / 'selection_locked.json').exists() else None
        if ev is None: lock(finals); ev = json.loads((ROOT / 'selection_locked.json').read_text())['evaluation_jobs']
        evj = {j['id']: j for j in finals}
        queue([evj[i] for i in ev], 'locked_evaluation', slots, evaluate=True)
        atomic(ROOT / 'status.json', dict(state='complete', updated=now()))
if __name__ == '__main__': main()
