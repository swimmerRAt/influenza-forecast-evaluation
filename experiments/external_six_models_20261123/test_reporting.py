"""Known-answer metric controls and complete synthetic reporting smoke."""
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import summarize as S
from plan import MODELS,FOLDS,job,candidates


def main():
    # Unequal country and age sample sizes must not become implicit weights.
    data=pd.DataFrame([dict(season=2024,age_group='a',horizon=1,e=0.)]*100+
                      [dict(season=2024,age_group='b',horizon=1,e=2.)])
    assert S.country_score(data,'e')==1.
    rows=[]
    for c in FOLDS:
        for m in MODELS:
            for season in [2024,2025]:
                for date in pd.date_range(f'{season}-09-02',periods=12,freq='7D'):
                    for age in ['a','b']:
                        for h in range(1,5):
                            rows.append(dict(fold=c,model=m,season=season,date=str(date.date()),age_group=age,horizon=h,
                                             ae_cal=1. if m=='PP-Former' else 1.25))
    ci=S.paired_bootstrap(pd.DataFrame(rows),reps=30)
    np.testing.assert_allclose(ci[['delta_smae_comparator_minus_pp','lower95','upper95']],.25)
    with tempfile.TemporaryDirectory(prefix='influenza_external_report_') as temp:
        root=Path(temp);(root/'jobs').mkdir();selections=[];finals=[];options=[]
        for code in FOLDS:
            keys=[]
            for split,seasons in [('val',[2022]),('cal',[2023]),('test',[2024,2025])]:
                for season in seasons:
                    for i,date in enumerate(pd.date_range(f'{season}-09-02',periods=12,freq='7D')):
                        for age in ['a','b']:
                            for h in range(1,5):
                                keys.append(dict(fold=code,split=split,season=season,date=str(date.date()),
                                    origin=str((date-pd.Timedelta(weeks=h)).date()),age_group=age,horizon=h,
                                    y_true=10.+i,sd=3.,high_threshold=18.))
            base=pd.DataFrame(keys)
            dest=root/'inputs'/code;dest.mkdir(parents=True)
            base.to_csv(dest/'fixed_keys.csv',index=False)
            for mi,m in enumerate(MODELS):
                group=[]
                for candidate in candidates(m)[:2]:
                    for seed in range(5):
                        j=job(m,code,candidate,seed);finals.append(j);group.append(j['id'])
                        out=root/'jobs'/j['id'];out.mkdir()
                        d=base.copy();d['y_pred']=d.y_true+(.1+mi*.1)+seed*.01
                        d.to_csv(out/'predictions.csv',index=False)
                        (out/'evaluation_complete.json').write_text('{}')
                        (out/'complete.json').write_text(json.dumps(dict(job=j,seconds=1,parameters=10,peak_memory_mib=1)))
                        # Calibration must be unaffected by changing test outcomes.
                        if mi==0 and seed==0:
                            _,scales=S.calibrate(d)
                            d.loc[d.split=='test','y_true']*=100
                            _,changed=S.calibrate(d)
                            assert scales==changed
                selections.append(dict(model=m,fold=code,members=group[:5],choice='c0',val_smae=.1))
                options += [dict(model=m,fold=code,option=c,val_smae=v,members=n) for c,v,n in [('c0',.1,5),('c1',.2,5),('equal_top2',.15,10)]]
        (root/'selection_locked.json').write_text(json.dumps(dict(selections=selections)))
        (root/'shortlist.json').write_text(json.dumps(dict(jobs=finals)))
        pd.DataFrame(options).to_csv(root/'validation_ensemble_selection.csv',index=False)
        S.summarize(root,reps=30)
        table=pd.read_csv(root/'summary/five_country_macro.csv')
        assert len(table)==6 and table.smae_calibrated.notna().all()
        assert (root/'summary/comparison.pdf').stat().st_size>1000
        assert len(pd.read_csv(root/'summary/leave_one_country_out.csv'))==35
        assert len(pd.read_csv(root/'summary/paired_block_bootstrap.csv'))==60
    (S.ROOT/'reporting_test.json').write_text(json.dumps(dict(passed=True,checks=[
        'equal age/season metric weights','known constant paired difference confidence intervals',
        'test-label perturbation cannot affect calibration',
        'full synthetic ensemble/calibration/strata/sensitivity/bootstrap/figures/report path'])))
    print('REPORTING TESTS PASSED')


if __name__=='__main__':main()
