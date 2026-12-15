"""sMAE aggregation used in the paper.

point error  = |y_pred - y_true| / sd, with sd the training-period SD of the fold x age group
macro(d, col) = mean over seasons of the mean over (age_group x horizon) cells of `col`
(original code: experiments/prof_feedback_20261210/bootlib.py::macro)."""
from evaluation import load_bootlib

macro = load_bootlib().macro


def point_error(df):
    """Standardised absolute error column as computed in the analysis scripts."""
    return (df['y_pred'] - df['y_true']).abs() / df['sd']


__all__ = ['macro', 'point_error']
