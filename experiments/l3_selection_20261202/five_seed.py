"""69-system-only, two-arm x five-seed reconstruction of manuscript PP."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run import HERE, ROOT, KEY, FOLDS, SOURCE, sha, dump, now, score, fixed_test, same_reference, sorted_frame

OUT=HERE/'five_seed_legacy69'
OUT.mkdir(exist_ok=True)
FILES=[ROOT/'rerun_1011/results'/f'preds_losszoo_P1b_realtime_s2_cj_A{arm}{suffix}.csv'
       for arm in [1,3] for suffix in ['', '_s34a', '_hb', '_hb34']]
LOSSES=['A_mse','C_pinball75','weight_hi_L0.4']
reference=pd.read_csv(HERE/'models/PP-Former/test_predictions.csv')
reference=reference[reference['mode']=='local']
denom=reference.groupby(['fold','age_group']).sd.first().to_dict()

def ensemble(split):
    frames=[]
    for path in FILES:
        d=pd.read_csv(path)
        d=d[d.split.eq(split)&d.condition.isin(LOSSES)].copy()
        d.date=pd.to_datetime(d.date,format='mixed').dt.strftime('%Y-%m-%d')
        frames.append(d)
    d=pd.concat(frames,ignore_index=True)
    ids=KEY+['condition','family','seed']
    assert not d.duplicated(ids).any()
    assert set(d.family)=={'peakaware_cj_A1','peakaware_cj_A3'}
    assert set(d.seed)=={0,1,2,3,4}
    grouped=d.groupby(KEY+['condition'])
    assert grouped.size().eq(10).all()
    assert grouped.y_true.nunique().eq(1).all()
    # Exact 2 x 5 membership, not merely ten arbitrary rows.
    members={(f,s) for f in ['peakaware_cj_A1','peakaware_cj_A3'] for s in range(5)}
    assert all(set(zip(g.family,g.seed))==members for _,g in grouped)
    e=grouped.agg(y_true=('y_true','first'),y_pred=('y_pred','mean')).reset_index()
    assert e.groupby(KEY).condition.nunique().eq(3).all()
    e['sd']=[denom[f,a] for f,a in zip(e.fold,e.age_group)]
    return e

val=ensemble('val')
scores=[]
for f in FOLDS:
    ref=None
    for c in LOSSES:
        g=sorted_frame(val[(val.fold==f)&(val.condition==c)])
        if ref is not None:same_reference(g,ref)
        ref=g
        scores.append(dict(fold=f,candidate=c,val_smae=score(g),n=len(g)))
v=pd.DataFrame(scores)
v.to_csv(OUT/'validation_scores.csv',index=False)
local={f:g.sort_values(['val_smae','candidate']).iloc[0].candidate for f,g in v.groupby('fold')}
p=v.groupby('candidate').val_smae.mean()
pooled=min(p.index,key=lambda c:(p[c],c))
lock=dict(created=now(),local=local,pooled={f:pooled for f in FOLDS},pooled_scores=p.to_dict(),
          members_per_candidate=10,seeds_per_arm=5,arms=['A1','A3'],source_systems=69,
          candidate_losses=LOSSES,files={str(p.relative_to(ROOT)):sha(p) for p in FILES},
          protocol_sha256=sha(HERE/'FIVE_SEED_PROTOCOL_KO.md'),code_sha256=sha(__file__))
dump(OUT/'selection_locked.json',lock)
print('Selection locked',local,'pooled',pooled,flush=True)
test=ensemble('test')
frames=[];rows=[]
for mode in ['local','pooled']:
    d=pd.concat([test[(test.fold==f)&(test.condition==lock[mode][f])] for f in FOLDS],ignore_index=True)
    d=fixed_test(d)
    same_reference(d,sorted_frame(reference))
    d['mode']=mode
    frames.append(d)
    for f,g in d.groupby('fold'):
        rows.append(dict(mode=mode,fold=f,loss=lock[mode][f],smae=score(g),n=len(g)))
a,b=(score(d) for d in frames)
comparison=pd.DataFrame([dict(model='PP-Former (69-only A1+A3; 5 seeds/arm)',local_smae=a,pooled_smae=b,delta=b-a,n=4690)])
comparison.to_csv(OUT/'comparison.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'season_scores.csv',index=False)
pd.concat(frames,ignore_index=True).to_csv(OUT/'paired_predictions.csv',index=False)
dump(OUT/'verification.json',dict(passed=True,all_cells_have_exact_two_arms_five_seeds=True,
    candidates_share_validation_keys=True,fixed_test_points=4690,targets_and_sd_match_latest=True,
    selection_sha256=sha(OUT/'selection_locked.json'),predictions_sha256=sha(OUT/'paired_predictions.csv')))
print(comparison.to_string(index=False))
