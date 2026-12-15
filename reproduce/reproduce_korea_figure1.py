"""Re-run the original analysis behind Table 3 (Korea), Figure 1A and Figure 1B and compare its output
with the archived result files, which are left untouched.

The original script is experiments/eid_v30_audit_20261211/scripts/korea_latest12.py. It is executed
here unchanged except for two things:
  1. its output folder is redirected to results/verification/rerun_korea_latest12/ so that the
     archived files (experiments/eid_v30_audit_20261211/csv/ and results/figures/) are not overwritten;
  2. the block that builds the origin-week side-by-side column (`K.system('reference', ...)`) is
     skipped, because it averages per-job prediction files from the weights archive, which is not
     distributed yet. Only origin_vs_completed_week_overall_smae.csv depends on it.

The bootstrap procedures are the original ones:
  * paired moving/circular block bootstrap over forecast-origin weeks (bootlib.boot), 2,000 replicates,
    4- and 8-week blocks, seeds 30000 + 10*subset (+ horizon offset 31000), shared resampling indices
    for all comparators within one call;
  * 28 historical peaks: numpy default_rng(20261211); i.i.d. indices (2000 x 28) and season-stratified
    indices drawn once before the comparator loop and reused for every comparator.

Then experiments/eid_v30_audit_20261211/scripts/figure_1b.py is run on the re-computed peak table and
its figure is written to results/verification/rerun_korea_latest12/figures/.

usage: python reproduce/reproduce_korea_figure1.py      (CPU, about 2-4 minutes)
Outputs: results/verification/rerun_korea_latest12/*.csv, results/verification/reproduce_korea_figure1.csv
         (file-by-file comparison), results/verification/logs/reproduce_korea_figure1_<UTC>.log
Exit code 0 = every compared file is reproduced (numbers equal within 1e-9).
"""
import io
import sys
import contextlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / 'experiments' / 'eid_v30_audit_20261211'
SCRIPT = AUD / 'scripts' / 'korea_latest12.py'
OUT = ROOT / 'results' / 'verification' / 'rerun_korea_latest12'
LOGS = ROOT / 'results' / 'verification' / 'logs'

# archived file -> re-computed file name
COMPARE = {
    'results/figures/figure1b_peak_paired.csv': 'latest_12model_peak_paired.csv',
    'results/figures/figure1b_peak_results.csv': 'latest_12model_peak_results.csv',
    'results/figures/figure1b_peak_definition_28.csv': 'peak_definition_28.csv',
    'results/figures/figure1a_high_activity_results.csv': 'latest_high_activity_results.csv',
    'results/tables/table3_korea_smae_by_subset.csv': 'latest_12model_smae_by_subset.csv',
    'results/tables/table3_korea_paired_comparisons.csv': 'latest_12model_paired_comparisons.csv',
    'results/tables/table3_korea_paired_comparisons_all_subsets.csv': 'latest_12model_paired_comparisons_all_subsets.csv',
    'experiments/eid_v30_audit_20261211/csv/latest_12model_peak_by_cell.csv': 'latest_12model_peak_by_cell.csv',
    'experiments/eid_v30_audit_20261211/csv/latest_12model_peak_by_season.csv': 'latest_12model_peak_by_season.csv',
    'experiments/eid_v30_audit_20261211/csv/latest_12model_peak_by_agegroup.csv': 'latest_12model_peak_by_agegroup.csv',
}

SKIP_OW = """ow = []
for m in NEURAL:
    s = K.system('reference', m)
    ow.append(s[KEY + ['y_pred', 'ae']].assign(model=m))
OW = pd.concat(ow)
"""
SKIP_OW_ROWS = """ow_rows = []
for m in NEURAL:
    o = keys.merge(OW[OW.model == m], on=KEY); o['season'] = o.fold
    ow_rows.append(dict(model=m, origin_week_smae=BL.macro(o, 'ae'), completed_week_smae=BL.macro(W, m)))
pd.DataFrame(ow_rows).to_csv(OUT / 'origin_vs_completed_week_overall_smae.csv', index=False)
"""
SKIP_PRINT = "print(pd.DataFrame(ow_rows).round(4))\n"
OUT_LINE = "OUT = Path(__file__).resolve().parents[1] / 'csv'\n"


def patched_source():
    src = SCRIPT.read_text()
    for old, new in [(OUT_LINE, f"OUT = Path({str(OUT)!r})\n"),
                     (SKIP_OW, "# [skipped: origin-week side column needs the weights archive]\n"),
                     (SKIP_OW_ROWS, "# [skipped: origin_vs_completed_week_overall_smae.csv]\n"),
                     (SKIP_PRINT, "")]:
        assert src.count(old) == 1, f'original script changed; cannot find: {old[:60]!r}'
        src = src.replace(old, new)
    return src


def compare(a, b):
    A, B = pd.read_csv(a), pd.read_csv(b)
    if list(A.columns) != list(B.columns) or len(A) != len(B):
        return False, f'shape/columns differ: {A.shape} vs {B.shape}', np.nan
    worst = 0.0
    for c in A.columns:
        x, y = A[c], B[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same_nan = np.array_equal(np.isnan(xv), np.isnan(yv))
            d = np.nanmax(np.abs(xv - yv)) if np.isfinite(xv).any() else 0.0
            worst = max(worst, float(d))
            if not same_nan or d > 1e-9:
                return False, f'column {c}: max abs diff {d:.3g}', worst
        elif not (x.astype(str).values == y.astype(str).values).all():
            return False, f'column {c}: text differs', worst
    return True, 'equal', worst


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'figures').mkdir(exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    rows = []
    with contextlib.redirect_stdout(buf):
        sys.path.insert(0, str(SCRIPT.parent))
        code = compile(patched_source(), str(SCRIPT), 'exec')
        exec(code, {'__file__': str(SCRIPT), '__name__': '__main__'})
        # Figure 1B drawing script, fed with the re-computed peak table
        fsrc = (AUD / 'scripts' / 'figure_1b.py').read_text()
        fsrc = fsrc.replace("H / 'csv/latest_12model_peak_results.csv'", "Path(%r)" % str(OUT / 'latest_12model_peak_results.csv'))
        fsrc = fsrc.replace("H / f'figures/updated_figure_1b.{ext}'", "Path(%r) / f'figure1b.{ext}'" % str(OUT / 'figures'))
        fsrc = fsrc.replace("H / 'figures/updated_figure_1b.tif'", "Path(%r)" % str(OUT / 'figures' / 'figure1b.tif'))
        exec(compile(fsrc, str(AUD / 'scripts' / 'figure_1b.py'), 'exec'),
             {'__file__': str(AUD / 'scripts' / 'figure_1b.py'), '__name__': '__main__'})
        for arch, new in COMPARE.items():
            ok, msg, worst = compare(ROOT / arch, OUT / new)
            rows.append(dict(archived_file=arch, recomputed_file=str((OUT / new).relative_to(ROOT)),
                             reproduced=ok, max_abs_diff=worst, detail=msg))
        res = pd.DataFrame(rows)
        pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)
        print('\n' + res.to_string(index=False))
        print(f'\n{int(res.reproduced.sum())}/{len(res)} archived files reproduced by the original procedure.')
    text = buf.getvalue()
    print(text)
    res.to_csv(ROOT / 'results' / 'verification' / 'reproduce_korea_figure1.csv', index=False)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (LOGS / f'reproduce_korea_figure1_{stamp}.log').write_text(
        f'command: python reproduce/reproduce_korea_figure1.py\nutc: {stamp}\npython: {sys.version.split()[0]}\n'
        f'numpy: {np.__version__}\npandas: {pd.__version__}\n\n' + text)
    sys.exit(0 if res.reproduced.all() else 1)


if __name__ == '__main__':
    main()
