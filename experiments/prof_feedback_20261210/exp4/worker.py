"""Train/evaluate one Exp4 job with the frozen VIII engine (no code change to the engine)."""
import argparse, importlib.util, json, sys, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[1]; K6 = P / 'korea_six_models_20261123'
def load(name, path, extra=None):
    if extra: sys.path.insert(0, str(extra))
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a = argparse.ArgumentParser(); a.add_argument('--arm', required=True); a.add_argument('--job-file', required=True)
a.add_argument('--evaluate', action='store_true'); a = a.parse_args()
if a.arm == 'korea_only':
    W = load('kr_worker', P / 'nopretrain_korea_only_20261206/worker.py'); W.configure(); B = W.B
elif a.arm == 'nopretrain_joint':
    W = load('mp_worker', P / 'matched_protocol_20261205/worker.py', P / 'matched_protocol_20261205'); W.configure('nopretrain'); B = W.B
else:
    B = load('run_job', K6 / 'run_job.py', K6); B.D.PANEL = K6 / 'inputs/kr_weekly_panel.csv'
B.ROOT = H / 'arms' / a.arm
def check_snapshot():
    for path, value in json.loads((H / 'manifest.json').read_text())['hashes'].items():
        if sha(P / path) != value: raise RuntimeError(f'Frozen input changed: {path}')
B.check_snapshot = check_snapshot
job = json.loads(Path(a.job_file).read_text())
B.evaluate(job) if a.evaluate else B.run(job)
