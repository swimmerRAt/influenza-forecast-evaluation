"""Round 2: train/evaluate one job on a frozen engine with a chosen publication-lag map.
--engine korea | korea_only | nopretrain_joint | external ; --lag ILI,DR,TEMP (weeks)
Engines and sources are read-only; outputs go to round2/gpu/arms/<arm>."""
import argparse, importlib.util, json, sys, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]
K6 = P / 'korea_six_models_20261123'; EX = P / 'external_six_models_20261123'
def load(name, path, extra=None):
    if extra: sys.path.insert(0, str(extra))
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a = argparse.ArgumentParser(); a.add_argument('--engine', required=True); a.add_argument('--arm', required=True)
a.add_argument('--lag', required=True); a.add_argument('--job-file', required=True)
a.add_argument('--evaluate', action='store_true'); a = a.parse_args()
if a.engine == 'korea_only':
    W = load('kr_worker', P / 'nopretrain_korea_only_20261206/worker.py'); W.configure(); B = W.B
elif a.engine == 'nopretrain_joint':
    W = load('mp_worker', P / 'matched_protocol_20261205/worker.py', P / 'matched_protocol_20261205'); W.configure('nopretrain'); B = W.B
elif a.engine == 'korea':
    B = load('run_job', K6 / 'run_job.py', K6); B.D.PANEL = K6 / 'inputs/kr_weekly_panel.csv'
elif a.engine == 'external':
    sys.path.insert(0, str(EX)); B = load('run_job', EX / 'run_job.py', EX)
else: raise SystemExit(a.engine)
import protocol as PR
ili, dr, tmp = (int(x) for x in a.lag.split(','))
def lag_map_of(name):
    assert name == 'P1b_realtime', name
    return PR._lag_map(ili, dr, tmp)
PR.lag_map_of = lag_map_of
B.ROOT = H / 'arms' / a.arm
manifest = json.loads((H / 'manifest.json').read_text())
def check_snapshot():
    for path, value in manifest['hashes'].items():
        if sha(P / path) != value: raise RuntimeError(f'Frozen input changed: {path}')
B.check_snapshot = check_snapshot
job = json.loads(Path(a.job_file).read_text())
B.evaluate(job) if a.evaluate else B.run(job)
