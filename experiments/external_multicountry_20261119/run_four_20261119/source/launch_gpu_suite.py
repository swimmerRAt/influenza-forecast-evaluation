"""Snapshot, schedule and monitor independent GPU jobs without CPU fallback."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ('legacy', 'blocked', 'noanchor', 'nopeak', 'nomulti', 'nopre', 'dlinear', 'patchtst')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(path)


def init(run):
    if run.exists():
        raise FileExistsError(run)
    (run/'source').mkdir(parents=True)
    (run/'logs').mkdir()
    (run/'inputs').mkdir()
    sources = list((ROOT/'rerun_1011/src').glob('*.py'))
    sources += [ROOT/'validation_1110'/name for name in
                ('experiment.py', 'gpu_suite.py', 'summarize_gpu_suite.py', 'launch_gpu_suite.py', 'test_gpu_suite.py')]
    for source in sources:
        shutil.copy2(source, run/'source'/source.name)
    inputs = [ROOT/'rerun_1011/data/panel'/name for name in
              ('kr_weekly_panel.csv', 'pretrain_big.csv', 'pretrain_bignh.csv')]
    inputs.append(ROOT/'rerun_1011/results/preds_baselines_P1b_realtime.csv')
    for source in inputs:
        shutil.copy2(source, run/'inputs'/source.name)
    jobs = []
    for seed in range(5):
        for variant in range(1, 5):
            for fold in ('F5', 'F2', 'F3', 'F4'):
                for ex in EXPERIMENTS:
                    jobs.append(dict(id=f'{ex}_A{variant}_{fold}_s{seed}', experiment=ex,
                                     variant=variant, fold=fold, seed=seed))
    manifest = dict(created_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                    project=str(ROOT), jobs=jobs, total=len(jobs),
                    python=sys.executable, data_hashes={str(p): sha(p) for p in inputs},
                    input_snapshot_hashes={p.name: sha(p) for p in (run/'inputs').iterdir()},
                    source_hashes={p.name: sha(p) for p in (run/'source').glob('*.py')},
                    scope='Retrospective point-forecast diagnostics, not prospective validation',
                    smoke=False)
    write_json(run/'manifest.json', manifest)
    print(run, len(jobs), 'jobs')


def free_memory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    return {int(line.split(',')[0]): int(line.split(',')[1]) for line in result.stdout.splitlines()}


def schedule(run, gpus, workers, smoke=False):
    lock = (run/'scheduler.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((run/'manifest.json').read_text())
    for name, expected in manifest['source_hashes'].items():
        if sha(run/'source'/name) != expected:
            raise ValueError(f'Snapshot changed: {name}')
    for name, expected in manifest['input_snapshot_hashes'].items():
        if sha(run/'inputs'/name) != expected:
            raise ValueError(f'Input snapshot changed: {name}')
    jobs = manifest['jobs']
    if smoke:
        # Every treatment plus both mixed-source paths and the northern corpus.
        jobs = [j for j in jobs if j['seed'] == 0 and j['fold'] == 'F5' and
                (j['variant'] == 1 or (j['experiment'] in ('legacy', 'blocked') and j['variant'] in (3, 4)))]
    base = run/('smoke' if smoke else 'jobs')
    pending = [j for j in jobs if not (base/j['id']/'complete.json').exists()]
    running, failed = {}, []
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    statefile = run/('smoke_status.json' if smoke else 'status.json')
    while pending or running:
        for pid, (process, job, gpu, log) in list(running.items()):
            code = process.poll()
            if code is not None:
                log.close()
                if code != 0 or not (base/job['id']/'complete.json').exists():
                    failed.append(dict(job=job['id'], returncode=code))
                    # Fail closed: do not burn through the queue on a shared bug.
                    stopping = True
                print('FINISHED', job['id'], 'rc', code, flush=True)
                del running[pid]
        if not stopping and pending:
            mem = free_memory()
            for gpu in gpus:
                active = sum(item[2] == gpu for item in running.values())
                while active < workers and pending and mem.get(gpu, 0) >= 2000:
                    job = pending.pop(0)
                    prefix = 'smoke_' if smoke else ''
                    log = (run/'logs'/f'{prefix}{job["id"]}.log').open('a')
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
                               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                               PYTHONUNBUFFERED='1', PP_VALIDATION_PROJECT_ROOT=manifest['project'])
                    env.pop('INFLU_SAVE_F5', None)
                    cmd = [sys.executable, '-u', str(run/'source/gpu_suite.py'),
                           '--run-dir', str(run), '--job', job['id']]
                    if smoke:
                        cmd.append('--smoke')
                    process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                    running[process.pid] = process, job, gpu, log
                    print('LAUNCHED', job['id'], 'GPU', gpu, 'PID', process.pid, flush=True)
                    active += 1
                    mem[gpu] -= 1500  # reserve during process/CUDA startup
        completed = sum((base/j['id']/'complete.json').exists() for j in jobs)
        write_json(statefile, dict(updated_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                   scheduler_pid=os.getpid(), total=len(jobs), completed=completed,
                   pending=len(pending), failed=failed, stopping=stopping,
                   running=[dict(pid=pid, job=v[1]['id'], gpu=v[2]) for pid, v in running.items()]))
        if stopping and not running:
            break
        if running or (pending and not stopping):
            time.sleep(5)
    if failed:
        raise RuntimeError(f'Queue stopped after failure: {failed}')
    if pending:
        print('STOPPED; rerun scheduler to resume remaining jobs', flush=True)
        return
    if not smoke:
        subprocess.run([sys.executable, str(run/'source/summarize_gpu_suite.py'),
                        '--run-dir', str(run)], check=True)
    print('ALL COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['init', 'run', 'smoke', 'status'])
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--workers-per-gpu', type=int, default=2)
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    if args.action == 'init':
        init(run)
    elif args.action == 'status':
        print((run/'status.json').read_text() if (run/'status.json').exists() else 'Not started')
    else:
        schedule(run, [int(v) for v in args.gpus.split(',')], args.workers_per_gpu,
                 args.action == 'smoke')
