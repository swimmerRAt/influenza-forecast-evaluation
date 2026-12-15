"""Train/evaluate one Korean-only PP-Former job with the frozen VIII engine.

No foreign data is read: spec['source'] is None (no pretraining, no backbone
adaptation stage) and spec['joint'] is False (no foreign windows mixed into
fine-tuning). The engine's own prepare() then never opens pretrain_*.csv.
"""
import argparse
import builtins
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT/'korea_six_models_20261123'
sys.path.insert(0, str(SOURCE))
import run_job as B  # noqa: E402
import hashlib  # noqa: E402

BASE_PREPARE = B.prepare
_open = builtins.open


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_snapshot():
    manifest = json.loads((HERE/'manifest.json').read_text())
    for path, value in manifest['hashes'].items():
        if sha(ROOT/path) != value:
            raise RuntimeError(f'Frozen input changed: {path}')


def guarded_open(file, *args, **kw):
    if Path(str(file)).name.startswith('pretrain_'):
        raise RuntimeError(f'Foreign data access blocked: {file}')
    return _open(file, *args, **kw)


def prepare(job, smoke=False):
    spec = job['spec']
    assert spec['source'] is None and spec['joint'] is False
    values = BASE_PREPARE(job, smoke)
    cfg, _, (X, Y, A, Xv, Yv, Av), _, _, source, sp, audit, n_groups, cutoff = values
    assert cfg.pretrain is False and source is None and sp is None and audit == []
    assert n_groups == 7 and cutoff is None and A.max() < 7 and Av.max() < 7
    return values


def configure():
    B.ROOT = HERE
    B.D.PANEL = SOURCE/'inputs/kr_weekly_panel.csv'
    B.check_snapshot = check_snapshot
    B.prepare = prepare
    builtins.open = guarded_open
    import pandas as pd
    base_read = pd.read_csv

    def read_csv(path, *a, **k):
        if Path(str(path)).name.startswith('pretrain_'):
            raise RuntimeError(f'Foreign data access blocked: {path}')
        return base_read(path, *a, **k)
    pd.read_csv = read_csv
    B.pd.read_csv = read_csv


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--job-file', required=True)
    p.add_argument('--evaluate', action='store_true')
    a = p.parse_args()
    job = json.loads(Path(a.job_file).read_text())
    configure()
    B.evaluate(job) if a.evaluate else B.run(job)
