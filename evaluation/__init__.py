"""Entry points to the original evaluation code (experiments/prof_feedback_20261210/bootlib.py).
Nothing is re-implemented: `macro` and `boot` are the functions used for every reported number."""
import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / 'experiments' / 'prof_feedback_20261210' / 'bootlib.py'


def load_bootlib():
    if 'bootlib' in sys.modules:
        return sys.modules['bootlib']
    spec = importlib.util.spec_from_file_location('bootlib', _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['bootlib'] = mod
    spec.loader.exec_module(mod)
    return mod
