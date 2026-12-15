"""Retrain one locked job with weather inputs restricted to the last completed week (2026-12-09).

Everything is identical to the paper run (same engine, spec, seed, folds, eval keys) except:
  weather channels (avg_temp, temp_range, avg_temp_lag1, avg_temp_lag2) are shifted by +1 week,
  so origin t uses the Mon-Sun week t-1 (completed before the Thursday release of ILI t-1)
  instead of the Mon-Sun week t (which ends after the forecast is issued).
Arms: reference (6 models, korea_six_models_20261123 locked members),
      nopeak (matched_protocol_20261205/arms/nopeak), korea_only (nopretrain_korea_only_20261206).
--no-lag reproduces the original input (pipeline control).
"""
import argparse, importlib.util, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
SOURCE = PROJ / 'korea_six_models_20261123'


def load(name, path, extra_path=None):
    if extra_path: sys.path.insert(0, str(extra_path))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True, choices=['reference', 'nopeak', 'korea_only'])
    p.add_argument('--job-file', required=True); p.add_argument('--evaluate', action='store_true')
    p.add_argument('--no-lag', action='store_true'); p.add_argument('--out-arm')
    a = p.parse_args()
    if a.arm == 'nopeak':
        W = load('mp_worker', PROJ / 'matched_protocol_20261205/worker.py', PROJ / 'matched_protocol_20261205')
        W.configure('nopeak'); B = W.B
    elif a.arm == 'korea_only':
        W = load('kr_worker', PROJ / 'nopretrain_korea_only_20261206/worker.py')
        W.configure(); B = W.B
    else:
        B = load('run_job', SOURCE / 'run_job.py', SOURCE)
        B.D.PANEL = SOURCE / 'inputs/kr_weekly_panel.csv'
    import protocol as P
    if not a.no_lag:
        orig = P.lag_map_of
        def lag_map_of(name):
            assert name == 'P1b_realtime', name
            return P._lag_map(1, 1, 1)
        P.lag_map_of = lag_map_of
    B.ROOT = HERE / 'arms' / (a.out_arm or a.arm)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    def check_snapshot():
        for path, value in manifest['hashes'].items():
            if B.sha(PROJ / path) != value: raise RuntimeError(f'Frozen input changed: {path}')
    B.check_snapshot = check_snapshot
    job = json.loads(Path(a.job_file).read_text())
    B.evaluate(job) if a.evaluate else B.run(job)


if __name__ == '__main__':
    main()
