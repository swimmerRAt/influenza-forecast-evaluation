"""Aggregate complete five-seed/four-variant ensembles, cal-only scaling."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
GRID = np.round(np.arange(.80, 1.41, .02), 2)


def summarize(run):
    run = Path(run)
    manifest = json.loads((run/'manifest.json').read_text())
    basepath = run/'inputs/preds_baselines_P1b_realtime.csv'
    baseline = pd.read_csv(basepath)
    keep = baseline[(baseline.model == 'persistence') & (baseline.split == 'test')].copy()
    keep['date'] = pd.to_datetime(keep.date).dt.strftime('%Y-%m-%d')
    keep = keep[KEY].drop_duplicates()
    if len(keep) != 4690:
        raise ValueError(f'Expected historical 4690-point cohort, got {len(keep)}')
    summaries, multipliers, cells = [], [], []
    for ex in dict.fromkeys(j['experiment'] for j in manifest['jobs']):
        jobs = [j for j in manifest['jobs'] if j['experiment'] == ex]
        if not all((run/'jobs'/j['id']/'complete.json').exists() for j in jobs):
            raise ValueError(f'Incomplete experiment {ex}; no partial ensemble scoring')
        parts = [pd.read_csv(run/'jobs'/j['id']/'predictions.csv') for j in jobs]
        raw = pd.concat(parts, ignore_index=True)
        if raw.duplicated(KEY + ['variant', 'seed']).any():
            raise ValueError('Duplicate seed/variant keys')
        if not (raw.groupby(KEY).size() == 20).all():
            raise ValueError('Every ensemble key must have four variants x five seeds')
        if not (raw.groupby(KEY)[['y_true', 'sd', 'high_threshold']].nunique() == 1).all().all():
            raise ValueError('Inconsistent targets or denominators')
        for label, sub in [('E4', raw)] + [(f'A{v}', raw[raw.variant == v]) for v in range(1, 5)]:
            e = sub.groupby(KEY, as_index=False).agg(y_true=('y_true', 'first'),
                y_pred=('y_pred', 'mean'), sd=('sd', 'first'), high_threshold=('high_threshold', 'first'))
            scales = {}
            for (fold, h), cal in e[e.split == 'cal'].groupby(['fold', 'horizon']):
                scores = [((k*cal.y_pred-cal.y_true).abs()/cal.sd).groupby(cal.age_group).mean().mean() for k in GRID]
                scales[(fold, h)] = float(GRID[np.argmin(scores)])
                multipliers.append(dict(experiment=ex, ensemble=label, fold=fold, horizon=h, k=scales[(fold,h)]))
            test = e[e.split == 'test'].merge(keep, on=KEY, how='inner', validate='one_to_one')
            if len(test) != 4690:
                raise ValueError('Missing fixed test keys')
            test['pred_cal'] = test.y_pred * [scales[f, h] for f, h in zip(test.fold, test.horizon)]
            test['experiment'], test['ensemble'] = ex, label
            if label == 'E4':
                cells.append(test)
            for stage, col in [('raw', 'y_pred'), ('calibrated', 'pred_cal')]:
                test['ae_z'] = (test[col]-test.y_true).abs()/test.sd
                strata = test.groupby(['fold', 'age_group', 'horizon']).ae_z.mean()
                for fold, value in strata.groupby(level=0).mean().items():
                    summaries.append(dict(experiment=ex, ensemble=label, stage=stage, fold=fold, smae=value))
    out = run/'summary'
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(summaries)
    table.to_csv(out/'season_smae.csv', index=False)
    table.groupby(['experiment', 'ensemble', 'stage'], as_index=False).smae.mean().to_csv(out/'mean_smae.csv', index=False)
    pd.DataFrame(multipliers).to_csv(out/'calibration.csv', index=False)
    combined = pd.concat(cells, ignore_index=True)
    combined['ae_z_raw'] = (combined.y_pred-combined.y_true).abs()/combined.sd
    combined['ae_z_cal'] = (combined.pred_cal-combined.y_true).abs()/combined.sd
    combined.to_csv(out/'ensemble_predictions.csv', index=False)
    combined.groupby(['experiment', 'fold', 'age_group', 'horizon'])[['ae_z_raw', 'ae_z_cal']].mean().to_csv(out/'stratified_smae.csv')
    combined[combined.y_true >= combined.high_threshold].groupby(
        ['experiment', 'fold', 'age_group', 'horizon'])[['ae_z_raw', 'ae_z_cal']].mean().to_csv(out/'high_ili_smae.csv')
    keep.to_csv(out/'test_keys.csv', index=False)
    paired = table[(table.ensemble == 'E4') & (table.stage == 'calibrated')].pivot(index='fold', columns='experiment', values='smae')
    paired.subtract(paired.blocked, axis=0).to_csv(out/'difference_vs_blocked_by_season.csv')
    print(table.groupby(['experiment', 'ensemble', 'stage']).smae.mean().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    summarize(parser.parse_args().run_dir)
