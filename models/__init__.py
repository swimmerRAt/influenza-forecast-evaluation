"""Entry points to the model code used in the paper.

Nothing here re-implements a model. The functions load the original, unmodified modules from
`experiments/` (the code that produced the reported results) and return their classes:

    from models import load_pp_former, load_official
    ModelConfig, PPFormer, patchify = load_pp_former()
    Official = load_official()          # wrapper around the vendored official baselines

See the "Model architecture" section of README.md for where each architecture lives.
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
K6 = REPO / 'experiments' / 'korea_six_models_20261123'


def _load(name, path, extra_paths=()):
    for p in extra_paths:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_pp_former():
    """Return (ModelConfig, PeakAwarePatchTST, patchify) from the original PP-Former source.
    `PeakAwarePatchTST` is the class name of PP-Former in the experiment code."""
    m = _load('ppformer_source_models', K6 / 'source' / 'models.py')
    return m.ModelConfig, m.PeakAwarePatchTST, m.patchify


def load_official():
    """Return the `Official` adapter that wraps the vendored official implementations of
    PatchTST, TimeBridge, TimeMixer, ModernTCN and iTransformer."""
    m = _load('k6_adapters', K6 / 'adapters.py', extra_paths=[K6 / 'dependencies'])
    return m.Official
