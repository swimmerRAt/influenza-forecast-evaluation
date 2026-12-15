"""Scientific controls for leakage, fixed evaluation keys and metric weights."""
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import run_job as R
from plan import MODELS,FOLDS,candidates,job
from summarize import macro,paired_bootstrap


class Controls(unittest.TestCase):
    def test_fixed_cohort_and_disjoint_targets(self):
        keys=[]
        for fold in FOLDS:
            cfg,fds,*_=R.prepare(job('PatchTST',fold,candidates('PatchTST')[0],0))
            for _,fd in fds:
                pools=[set(fd._pool(s)) for s in ['train','val','cal','test']]
                for i,p in enumerate(pools):
                    for q in pools[i+1:]:self.assertFalse(p&q)
                self.assertTrue((np.diff(fd.dates)==np.timedelta64(7,'D')).all())
                for split,pool in zip(['train','val','cal','test'],pools):
                    origins,_,_=fd.windows(split)
                    self.assertTrue(all(t+h in pool for t in origins for h in range(1,5)))
                for h in range(1,5):
                    _,targets=fd.test_targets(h)
                    keys.extend((fold,'test',fd.age,h,str(pd.Timestamp(fd.dates[t]).date())) for t in targets)
        own=pd.DataFrame(keys,columns=R.KEY)
        baseline=pd.read_csv(R.ROOT/'inputs/preds_baselines_P1b_realtime.csv')
        fixed=baseline[(baseline.model=='persistence')&(baseline.split=='test')][R.KEY].drop_duplicates()
        self.assertEqual(len(fixed),4690)
        joined=fixed.merge(own,on=R.KEY,validate='one_to_one')
        self.assertEqual(len(joined),4690)

    def test_test_labels_cannot_change_training_or_scaling(self):
        j=job('PatchTST','F5',candidates('PatchTST')[0],0)
        original=R.prepare(j)
        cache=R.D._panel_cache.copy(deep=True)
        try:
            R.D._panel_cache.loc[R.D._panel_cache.season==2025,'ili']=1e9
            changed=R.prepare(j)
            for a,b in zip(original[2],changed[2]):np.testing.assert_array_equal(a,b)
            for name in ['x_mu','x_sd','y_mu','y_sd']:
                np.testing.assert_array_equal(getattr(original[3],name),getattr(changed[3],name))
        finally:R.D._panel_cache=cache

    def test_source_cutoff_and_blocked_dependencies(self):
        p=R.prepare(job('PP-Former','F2',candidates('PP-Former')[3],0))
        cfg,fds,arrays,sc,sd,source,sp,audit,n_groups,cutoff=p
        self.assertEqual(n_groups,8)
        self.assertTrue(source is not None)
        for row in audit:
            self.assertEqual(row['raw_dependency_overlap'],0)
            if row['train_dependency_end'] and row['val_dependency_start']:
                self.assertLess(pd.Timestamp(row['train_dependency_end']),pd.Timestamp(row['val_dependency_start']))
            if row['val_dependency_start']:
                self.assertLessEqual(pd.Timestamp(row['val_dependency_start']),cutoff)
        for _,fd in fds:
            for h in range(1,5):
                o,_=fd.test_targets(h)
                self.assertLess(cutoff,pd.Timestamp(fd.dates[o[0]]))

    def test_equal_stratum_weights(self):
        d=pd.DataFrame([dict(fold='F2',age_group='a',horizon=1,ae=0)]*100+
                       [dict(fold='F2',age_group='b',horizon=1,ae=2)])
        self.assertEqual(macro(d),1.)

    def test_paired_bootstrap_constant_difference(self):
        rows=[]
        for m in MODELS:
            for f in FOLDS:
                for day in pd.date_range('2020-01-06',periods=12,freq='7D'):
                    for a in ['a','b']:
                        for h in [1,2,3,4]:
                            rows.append(dict(model=m,fold=f,date=str(day.date()),age_group=a,horizon=h,
                                             ae_cal=1. if m=='PP-Former' else 1.25))
        d=paired_bootstrap(pd.DataFrame(rows),reps=20)
        np.testing.assert_allclose(d[['delta_smae_comparator_minus_pp','lower95','upper95']],.25)


if __name__=='__main__':unittest.main(verbosity=2)
