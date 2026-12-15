"""Paired block bootstrap over forecast-origin weeks (original code:
experiments/prof_feedback_20261210/bootlib.py::boot and ::summarize).
kind='mbb' moving blocks without wrap, kind='cbb' circular blocks; 2,000 replicates and
4- or 8-week blocks in the paper. All ages and horizons of one origin are resampled together and
all compared series share the same resampled origins."""
from evaluation import load_bootlib

_b = load_bootlib()
boot, summarize = _b.boot, _b.summarize
__all__ = ['boot', 'summarize']
