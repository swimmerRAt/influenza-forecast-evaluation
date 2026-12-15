"""Resumable GPU queue for Exp4: train (skipped if complete) then evaluate. New trainings first.
Usage: launch.py SLOTS   (comma list of GPU ids, one per concurrent slot)"""
import json, os, subprocess, sys, time, datetime as dt, fcntl
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; PROJ = H.parents[1]
PY = 'python'  # original server interpreter path removed; uses python from PATH
SLOTS = [int(x) for x in sys.argv[1].split(',')]
def now(): return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec='seconds')
plan = pd.read_csv(H / 'plan.csv')
plan['pri'] = (plan.origin == 'copied').astype(int)
queue = [(r.arm, r.job) for r in plan.sort_values(['pri', 'job']).itertuples()]
def done(q): return (H / 'arms' / q[0] / 'jobs' / q[1] / 'evaluation_complete.json').exists()
def cmd(q, ev):
    return f"{PY} {H/'worker.py'} --arm {q[0]} --job-file {H/'arms'/q[0]/'job_specs'/(q[1]+'.json')}" + (' --evaluate' if ev else '')
with open(H / 'queue.lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    todo = [q for q in queue if not done(q)]; running = {}; failed = []; t0 = now()
    retries = {}
    while todo or running:
        for s, gpu in enumerate(SLOTS):
            if s in running or not todo: continue
            q = todo.pop(0); log = H / 'logs' / f'{q[0]}__{q[1]}.log'
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1', 'MPLCONFIGDIR': '/tmp/claude-1001/mpl'}
            p = subprocess.Popen(f'{cmd(q, False)} && {cmd(q, True)}', shell=True, cwd=PROJ, env=env,
                                 stdout=open(log, 'a'), stderr=subprocess.STDOUT)
            running[s] = (p, q)
        for s, (p, q) in list(running.items()):
            if p.poll() is None: continue
            del running[s]
            if p.returncode or not done(q):
                retries[q] = retries.get(q, 0) + 1
                if retries[q] <= 2: todo.append(q)
                else: failed.append(f'{q[0]}/{q[1]} rc={p.returncode}')
        n = sum(done(q) for q in queue)
        (H / 'status.json').write_text(json.dumps(dict(started=t0, updated=now(), total=len(queue), completed=n,
            running=[f'{q[0]}/{q[1]}' for _, q in running.values()], failed=failed), indent=1))
        time.sleep(5)
    (H / 'status.json').write_text(json.dumps(dict(started=t0, updated=now(), total=len(queue),
        completed=sum(done(q) for q in queue), failed=failed, state='complete'), indent=1))
