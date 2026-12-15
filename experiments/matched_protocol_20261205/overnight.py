"""Detached supervisor; adopt live jobs and resume only after all workers exit."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KST = timezone(timedelta(hours=9))


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def processes(script):
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p/'cmdline').read_bytes().split(b'\0')
            if any(a.endswith(('matched_protocol_20261205/'+script).encode()) for a in args):
                found.append(int(p.name))
        except OSError:
            pass
    return found


def launch(script, logfile, *args):
    with (HERE/logfile).open('a') as log:
        proc = subprocess.Popen([sys.executable, '-u', str(HERE/script), *args],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, 'OMP_NUM_THREADS': '1',
                                     'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    print(datetime.now(KST).isoformat(), 'START', script, proc.pid, flush=True)
    return proc


def main():
    lock = (HERE/'overnight.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    restarts = {'training': 0, 'report': 0}
    children = []
    while True:
        for child in children:
            child.poll()
        state = read(HERE/'status.json')
        reports = read(HERE/'report_status.json')
        runners = processes('run.py')
        workers = processes('worker.py')
        watchers = processes('watch_reports.py')
        complete = state.get('state') == 'complete' and read(HERE/'final_checks.json').get('passed') is True
        failure = (bool(state.get('failures')) or reports.get('state') == 'failed'
                   or any(n >= 3 for n in restarts.values()))
        if not complete and not failure:
            if not runners and not workers and state.get('state') != 'training_and_evaluation_complete':
                children.append(launch('run.py', 'run.log', '--slots', '0,0,1,1'))
                restarts['training'] += 1
            if not watchers:
                children.append(launch('watch_reports.py', 'report.log'))
                restarts['report'] += 1
        payload = dict(updated=datetime.now(KST).isoformat(), pid=os.getpid(),
                       state='complete' if complete else 'needs_attention' if failure else 'monitoring',
                       training_pids=processes('run.py'), worker_pids=processes('worker.py'),
                       report_pids=processes('watch_reports.py'), restarts=restarts,
                       training=state, reporting=reports)
        tmp = HERE/'overnight_status.json.tmp'
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
        tmp.replace(HERE/'overnight_status.json')
        if complete or failure:
            print(payload['updated'], payload['state'], flush=True)
            return 0 if complete else 1
        time.sleep(30)


if __name__ == '__main__':
    sys.exit(main())
