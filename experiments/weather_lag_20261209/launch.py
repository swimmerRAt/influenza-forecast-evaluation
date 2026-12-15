"""Resumable queue: each locked job x {nolag, lag}: train then evaluate. PP-Former arms first.
Does not touch other users' processes. Writes status.json."""
import json, os, subprocess, sys, time, datetime as dt, fcntl, shutil
from pathlib import Path
H = Path(__file__).resolve().parent; PROJ = H.parent
PY = 'python'  # original server interpreter path removed; uses python from PATH
SLOTS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '1,1,1,1,1,1,0,0,0,0,0,0').split(',')]
def now(): return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec='seconds')
queue = []
for arm in ['reference', 'nopeak', 'korea_only']:
    for cond in ['lag', 'nolag']:
        out = H / 'arms' / f'{arm}_{cond}'
        (out / 'jobs').mkdir(parents=True, exist_ok=True)
        for l in ['inputs', 'source', 'dependencies', 'vendor']:
            if not (out / l).exists(): os.symlink(PROJ / 'korea_six_models_20261123' / l, out / l)
        shutil.copy(H / 'arms' / arm / 'selection_locked.json', out / 'selection_locked.json')
        for f in sorted((H / 'arms' / arm / 'job_specs').glob('*.json')):
            j = json.loads(f.read_text())
            pri = 0 if j['model'] == 'PP-Former' else 1
            queue.append((pri, j['fold'], arm, cond, f))
queue.sort(key=lambda q: (q[0], q[2] != 'reference', q[3], q[1], q[4].name))
def done(q): return (H / 'arms' / f'{q[2]}_{q[3]}' / 'jobs' / q[4].stem / 'evaluation_complete.json').exists()
def cmd(q, evaluate):
    c = [PY, str(H / 'worker.py'), '--arm', q[2], '--out-arm', f'{q[2]}_{q[3]}', '--job-file', str(q[4])]
    if q[3] == 'nolag': c.append('--no-lag')
    if evaluate: c.append('--evaluate')
    return ' '.join(c)
with open(H / 'queue.lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    todo = [q for q in queue if not done(q)]; running = {}; failed = []; total = len(queue); t0 = now()
    while todo or running:
        for s, gpu in enumerate(SLOTS):
            if s in running or not todo or failed: continue
            q = todo.pop(0); log = H / 'logs' / f'{q[2]}_{q[3]}_{q[4].stem}.log'
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}
            p = subprocess.Popen(f'{cmd(q, False)} && {cmd(q, True)}', shell=True, cwd=PROJ, env=env,
                                 stdout=open(log, 'a'), stderr=subprocess.STDOUT)
            running[s] = (p, q)
        for s, (p, q) in list(running.items()):
            if p.poll() is None: continue
            del running[s]
            if p.returncode or not done(q): failed.append(f'{q[2]}_{q[3]}/{q[4].stem} rc={p.returncode}')
        n = sum(done(q) for q in queue)
        (H / 'status.json').write_text(json.dumps(dict(started=t0, updated=now(), total=total, completed=n,
            running=[f'{q[2]}_{q[3]}/{q[4].stem}' for _, q in running.values()], failed=failed), indent=1))
        if failed and not running: raise SystemExit(f'failed: {failed}')
        time.sleep(10)
    (H / 'status.json').write_text(json.dumps(dict(started=t0, updated=now(), total=total, completed=total, state='complete'), indent=1))
