"""Scientific invariants for split isolation and controlled ablations."""
import unittest
import json
import tempfile
import contextlib
import io
from pathlib import Path
import numpy as np
import pandas as pd
import gpu_suite as S


class ScientificControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = S.make_config()
        cls.fold = next(f for f in S.T.make_folds(nested=True) if f.fold_id == 'F5')

    def test_anchor_ablation_only_changes_target_transform(self):
        a = S.prepare(self.fold, 3, 0, 'blocked', self.cfg)
        b = S.prepare(self.fold, 3, 0, 'noanchor', self.cfg)
        for x, y in zip(a[1], b[1]):
            np.testing.assert_array_equal(x, y)
        for sc, no in zip(a[2:4], b[2:4]):
            for key in ('x_mu', 'x_sd', 'y_mu', 'y_sd'):
                np.testing.assert_array_equal(getattr(sc, key), getattr(no, key))
            self.assertTrue(sc.anchor)
            self.assertFalse(no.anchor)
        X, Y, A = a[1][:3]
        np.testing.assert_allclose(a[2].inv_y(a[2].ty(Y, A, X), A, X), Y, atol=1e-10)
        np.testing.assert_allclose(b[2].inv_y(b[2].ty(Y, A, X), A, X), Y, atol=1e-10)
        self.assertEqual(a[-1], 8)

    def test_validation_perturbation_cannot_change_pretraining(self):
        fd = S.T.FoldData(self.fold, '19-49', lag_map=self.cfg.lag_map)
        Y = S.T.collect([(0, fd)], 'train')[1]
        for source in ('big', 'bignh'):
            d = pd.read_csv(S.T.BASE/f'data/panel/pretrain_{source}.csv', parse_dates=['date'])
            d = d[d.date < fd.df.loc[fd.te_idx[0], 'date']]
            parts, audit = S.clean_windows(d, self.cfg, Y)
            altered = d.copy()
            for _, group in altered.groupby('country'):
                ix = group.sort_values('date').index
                altered.loc[ix[int(.85*len(ix)):], [c for c in S.T.FEATURES if c in altered]] = 123456.
            other, _ = S.clean_windows(altered, self.cfg, Y)
            for x, y in zip(parts[0], other[0]):
                np.testing.assert_array_equal(x, y)
            self.assertGreater(len(parts[1][0]), 0)
            for row in audit:
                if row['n_train'] and row['n_val']:
                    self.assertLess(row['train_dependency_end'], row['val_dependency_start'])

    def test_fixed_historical_cohort(self):
        d = pd.read_csv(S.T.BASE/'results/preds_baselines_P1b_realtime.csv')
        d = d[(d.model == 'persistence') & (d.split == 'test')]
        self.assertEqual(len(d[['fold', 'age_group', 'horizon', 'date']].drop_duplicates()), 4690)

    def test_ensemble_calibration_and_incomplete_rejection(self):
        from summarize_gpu_suite import summarize, KEY
        raw = pd.read_csv(S.T.BASE/'results/preds_baselines_P1b_realtime.csv')
        raw = raw[(raw.model == 'persistence') & (raw.split == 'test')].copy()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'inputs').mkdir()
            raw.to_csv(root/'inputs/preds_baselines_P1b_realtime.csv', index=False)
            jobs = []
            for fold, frame in raw.groupby('fold'):
                cal = frame.drop_duplicates(['age_group', 'horizon']).copy()
                cal['split'] = 'cal'
                frame = pd.concat([frame, cal], ignore_index=True)
                frame['sd'] = 1.
                frame['high_threshold'] = 0.
                # Cal chooses 1.20. Test predictions deliberately use 1.10:
                # selecting k from test instead would incorrectly achieve zero.
                frame['y_pred'] = frame.y_true / np.where(frame.split == 'cal', 1.20, 1.10)
                for variant in range(1, 5):
                    for seed in range(5):
                        ident = f'blocked_A{variant}_{fold}_s{seed}'
                        jobs.append(dict(id=ident, experiment='blocked', fold=fold, variant=variant, seed=seed))
                        out = root/'jobs'/ident
                        out.mkdir(parents=True)
                        frame.assign(variant=variant, seed=seed)[KEY+['y_true', 'y_pred', 'sd', 'high_threshold', 'variant', 'seed']].to_csv(out/'predictions.csv', index=False)
                        (out/'complete.json').write_text('{}')
            (root/'manifest.json').write_text(json.dumps(dict(project=str(S.PROJECT), jobs=jobs)))
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(root)
            mult = pd.read_csv(root/'summary/calibration.csv')
            np.testing.assert_allclose(mult.k, 1.20)
            cells = pd.read_csv(root/'summary/ensemble_predictions.csv')
            self.assertEqual(len(cells), 4690)
            np.testing.assert_allclose(cells.pred_cal, cells.y_true*1.20/1.10)
            (root/'jobs'/jobs[0]['id']/'complete.json').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete experiment'):
                summarize(root)


if __name__ == '__main__':
    unittest.main()
