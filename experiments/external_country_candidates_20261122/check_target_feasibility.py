"""Read-only candidate audit, using archived target-window code; no model fits."""
from pathlib import Path
from types import SimpleNamespace
import ast
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'target_feasibility'
OUT.mkdir(exist_ok=True)
FEATURES = ['ili', 'delta_ili', 'week_sin', 'week_cos', 'days_since_peak', 'ili_lag1', 'ili_lag2', 'ili_lag3']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def node(path, name, kind):
    return next(x for x in ast.parse(path.read_text()).body if isinstance(x, kind) and x.name == name)


runner = ROOT / 'external_multicountry_20261119/run_four.py'
dataset = ROOT / 'external_multicountry_20261119/run_four_20261119/source/dataset.py'
ns = dict(np=np, pd=pd, TARGET='ili', MAX_H=4, FEATURES=FEATURES)
exec(compile(ast.Module(body=[node(runner, 'features', ast.FunctionDef)], type_ignores=[]), str(runner), 'exec'), ns)
exec(compile(ast.Module(body=[node(dataset, 'FoldData', ast.ClassDef)], type_ignores=[]), str(dataset), 'exec'), ns)


class CandidateFold(ns['FoldData']):
    # Exact history/continuity rule from run_four.setup.ExternalFoldData.
    def _span_ok(self, t):
        start = t-self.L+1-12
        return start >= 0 and bool(self.valid[start:t+1].all()) and bool((np.diff(self.dates[start:t+1]) == np.timedelta64(7, 'D')).all())


def make_panel(g):
    g = g.sort_values('date').set_index('date').reindex(pd.date_range(g.date.min(), g.date.max(), freq='W-MON')).rename_axis('date').reset_index()
    iso = g.date.dt.isocalendar()
    g['iso_week'] = iso.week.astype(int)
    g['season'] = iso.year.astype(int) - (iso.week < 36).astype(int)
    yw = iso.year*100 + iso.week
    g.loc[yw.between(202014, 202222), 'ili'] = np.nan
    g['age_group'] = 'total'
    return ns['features'](g)


def main():
    fp = HERE / 'raw/france_ili.csv'
    pp = HERE / 'raw/portugal_daily.csv'
    for p in [fp, pp]:
        assert sha(p) == json.loads(p.with_name(p.name+'.metadata.json').read_text())['sha256']
    fr = pd.read_csv(fp, comment='#')
    fr['date'] = pd.to_datetime(fr.week.astype(str)+'-1', format='%G%V-%u')
    fr['ili'] = pd.to_numeric(fr.inc100, errors='coerce')
    assert not fr.date.duplicated().any()
    pt = pd.read_csv(pp, parse_dates=['dia'])
    assert not pt.duplicated(['dia', 'regiao']).any()
    regions = sorted(pt.regiao.unique())
    assert len(regions) == 5
    pt['date'] = pt.dia - pd.to_timedelta(pt.dia.dt.weekday, unit='D')
    den, num = 'no_consultas_nos_csp', 'no_consultas_gripe_nos_csp'
    pt['numeric_ok'] = (np.isfinite(pt[den]) & np.isfinite(pt[num]) & pt[den].ge(0) & pt[num].ge(0) & pt[num].le(pt[den]))
    wg = pt.groupby('date').agg(rows=('dia','size'), days=('dia','nunique'), regions=('regiao','nunique'),
        numeric_ok=('numeric_ok','all'), numerator=(num,'sum'), denominator=(den,'sum')).reset_index()
    wg['complete'] = wg.rows.eq(35) & wg.days.eq(7) & wg.regions.eq(5) & wg.numeric_ok & wg.denominator.gt(0)
    wg['ili'] = np.where(wg.complete, 1000*wg.numerator/wg.denominator, np.nan)
    wg.to_csv(OUT/'portugal_weekly_aggregation.csv', index=False)
    expected_test = pd.date_range('2024-09-02', '2026-08-24', freq='W-MON')
    expected_cal = pd.date_range('2023-09-04', '2024-08-26', freq='W-MON')
    cases = [('France_full',fr), ('France_since2010',fr[fr.date.ge('2010-01-04')]), ('Portugal',wg)]
    summary = []; keys = []
    for name, g in cases:
        panel = make_panel(g[['date','ili']].copy())
        panel = panel[panel.season.le(2025)].copy()
        ns['load_panel'] = lambda: panel.copy()
        fold = SimpleNamespace(train_seasons=sorted(panel.loc[panel.season.lt(2022),'season'].unique()),
                               val_season=2022, cal_season=2023, test_season=2024)
        fd = CandidateFold(fold, 'total', seq_len=16,
                           lag_map={x:1 for x in FEATURES if x not in ['week_sin','week_cos']})
        fd.te_idx = np.where(np.isin(fd.season, [2024,2025]) & fd.valid)[0]
        row = dict(candidate=name, first=str(panel.date.min().date()), last=str(panel.date.max().date()),
                   train_windows=len(fd.windows('train')[0]), tune_windows=len(fd.windows('val')[0]),
                   training_sd=float(np.std(fd.y_train)), invalid_target_rows=int((~panel.valid).sum()))
        for split, expected in [('cal',expected_cal), ('test',expected_test)]:
            for h in range(1,5):
                origin, target = fd.test_targets(h,split)
                actual = pd.DatetimeIndex(fd.dates[target])
                missing = expected.difference(actual)
                row[f'{split}_h{h}_weeks'] = len(actual)
                row[f'{split}_h{h}_missing'] = len(missing)
                for t,j in zip(origin,target):
                    keys.append(dict(candidate=name, split=split, horizon=h,
                        origin=str(pd.Timestamp(fd.dates[t]).date()), target=str(pd.Timestamp(fd.dates[j]).date())))
                assert len(missing)==0 and len(actual)==len(expected), (name,split,h)
        assert row['train_windows'] > 0 and row['tune_windows'] > 0 and row['training_sd'] > 0
        panel.to_csv(OUT/f'{name}_candidate_panel.csv',index=False)
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(keys).to_csv(OUT/'expected_keys.csv',index=False)
    (OUT/'audit.json').write_text(json.dumps(dict(input_hashes={str(p.relative_to(ROOT)):sha(p) for p in [fp,pp,runner,dataset]},
        scope='Data and target-window feasibility only; no neural fits, no performance selection',
        policy='W36-W35; train seasons <2022; tune 2022; cal 2023; test 2024/2025; COVID2020W14-2022W22 excluded',
        portugal_aggregation='1000 * sum(diagnosis visits) / sum(all visits); require 35 date-region rows per week',
        outstanding=['Portugal R80 case-definition stability before 2023 requires confirmation',
                     'France pre/post2020 surveillance-method change remains',
                     'Pretraining country exclusion and leakage perturbation tests required before a full run']),indent=2))
    print(pd.DataFrame(summary)[['candidate','train_windows','tune_windows','cal_h1_weeks','test_h1_weeks','training_sd']].to_string(index=False))


if __name__ == '__main__':
    main()
