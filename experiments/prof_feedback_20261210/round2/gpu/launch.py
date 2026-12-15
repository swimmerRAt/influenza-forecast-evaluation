"""Resumable GPU queue for round 2. Train (skip if complete) then evaluate.
Phase 2: when all seed-0 candidates of a non-PP model x fold in lagw_pretrain are trained, the top-2 by validation sMAE
get seeds 1-4 (same rule as korea_six_models_20261123/launch.py). Starts a job only if the GPU has >=3 GiB free.
Usage: launch.py SLOTS (comma list of GPU ids, one per concurrent slot)"""
import json, os, subprocess, sys, time, datetime as dt, fcntl, shutil
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; PROJ = H.parents[2]
WL = PROJ / 'weather_lag_20261209/arms/reference_lag/jobs'
PY = 'python'  # original server interpreter path removed; uses python from PATH
SLOTS = [int(x) for x in sys.argv[1].split(',')]
ORDER = {'lagw_pretrain': 0, 'lagw_korea_only': 2, 'lagw_nopretrain_joint': 2, 'd2_korea': 3, 'ext_d2': 4, 'ext_d1': 5}
def now(): return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec='seconds')
def gpu_free():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(l.split(',')[0]): int(l.split(',')[1]) for l in out.strip().splitlines()}
plan = pd.read_csv(H / 'plan.csv')
def pri(r): return (ORDER[r.arm] + (0 if (r.arm != 'lagw_pretrain' or r.model != 'PP-Former') else 1), r.origin == 'copied', r.fold, r.job)
def done(arm, jid): return (H / 'arms' / arm / 'jobs' / jid / 'evaluation_complete.json').exists()
def trained(arm, jid): return (H / 'arms' / arm / 'jobs' / jid / 'complete.json').exists()
def cmd(r, ev):
    return (f"{PY} {H/'worker.py'} --engine {r.engine} --arm {r.arm} --lag {r.lag} "
            f"--job-file {H/'arms'/r.arm/'job_specs'/(r.job+'.json')}" + (' --evaluate' if ev else ''))
def phase2():
    global plan
    lp = plan[(plan.arm == 'lagw_pretrain') & (plan.model != 'PP-Former') & (plan.seed == 0)]
    added = []
    for (m, f), g in lp.groupby(['model', 'fold']):
        if (plan[(plan.arm == 'lagw_pretrain') & (plan.model == m) & (plan.fold == f) & (plan.seed > 0)]).shape[0]: continue
        if not all(trained('lagw_pretrain', j) for j in g.job): continue
        sc = sorted((json.loads((H / 'arms/lagw_pretrain/jobs' / j / 'complete.json').read_text())['val_smae'], j) for j in g.job)
        for _, j in sc[:2]:
            base = json.loads((H / 'arms/lagw_pretrain/job_specs' / f'{j}.json').read_text())
            for s in range(1, 5):
                nj = {**base, 'id': j[:-1] + str(s), 'seed': s}
                (H / 'arms/lagw_pretrain/job_specs' / f"{nj['id']}.json").write_text(json.dumps(nj))
                origin = 'new'; src = WL / nj['id']
                if (src / 'complete.json').exists() and json.loads((src / 'complete.json').read_text())['job'] == nj:
                    shutil.copytree(src, H / 'arms/lagw_pretrain/jobs' / nj['id'], dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns('predictions.csv', 'evaluation_complete.json'))
                    origin = 'copied'
                r = plan[plan.job == j].iloc[0].to_dict(); r.update(job=nj['id'], seed=s, phase=2, origin=origin)
                added.append(r)
        sl = H / 'arms/lagw_pretrain/selection_locked.json'; d = json.loads(sl.read_text())
        d['evaluation_jobs'] += [r['job'] for r in added if r['model'] == m and r['fold'] == f]; sl.write_text(json.dumps(d, indent=1))
    if added:
        plan = pd.concat([plan, pd.DataFrame(added)], ignore_index=True); plan.to_csv(H / 'plan.csv', index=False)
    return [r for r in plan.itertuples() if r.job in {a['job'] for a in added}]
with open(H / 'queue.lock', 'w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    todo = sorted([r for r in plan.itertuples() if not done(r.arm, r.job)], key=pri)
    running = {}; failed = []; retries = {}; t0 = now()
    while True:
        new = phase2()
        if new: todo = sorted(todo + new, key=pri)
        free = gpu_free()
        for s, gpu in enumerate(SLOTS):
            if s in running or not todo or free.get(gpu, 0) < 3072: continue
            r = todo.pop(0); log = H / 'logs' / f'{r.arm}__{r.job}.log'
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'OPENBLAS_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1', 'MPLCONFIGDIR': '/tmp/claude-1001/mpl'}
            p = subprocess.Popen(f'{cmd(r, False)} && {cmd(r, True)}', shell=True, cwd=PROJ, env=env,
                                 stdout=open(log, 'a'), stderr=subprocess.STDOUT)
            running[s] = (p, r); free[gpu] -= 1536
        for s, (p, r) in list(running.items()):
            if p.poll() is None: continue
            del running[s]
            if p.returncode or not done(r.arm, r.job):
                retries[r.job + r.arm] = retries.get(r.job + r.arm, 0) + 1
                if retries[r.job + r.arm] <= 2: todo.append(r)
                else: failed.append(f'{r.arm}/{r.job} rc={p.returncode}')
        n = sum(done(r.arm, r.job) for r in plan.itertuples())
        st = dict(started=t0, updated=now(), total=len(plan), completed=n, pending=len(todo),
                  running=[f'{r.arm}/{r.job}' for _, r in running.values()], failed=failed)
        if not todo and not running:
            if not phase2() and len(plan[(plan.arm == 'lagw_pretrain') & (plan.seed > 0) & (plan.model != 'PP-Former')]) >= 192:
                st['state'] = 'complete'; (H / 'status.json').write_text(json.dumps(st, indent=1)); break
        (H / 'status.json').write_text(json.dumps(st, indent=1))
        time.sleep(5)
