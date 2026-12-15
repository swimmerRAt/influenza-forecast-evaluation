"""Preflight: fixed P0 cohorts and deterministic, coefficient-matched selectors."""
from common import *
import worker as W
import torch

def main():
    torch.manual_seed(17)
    x=torch.randn(7,13,4,15)
    state=torch.random.get_rng_state().clone()
    whole=W.selection_scores(x,1,'random')
    split=torch.cat([W.selection_scores(x[:3],1,'random'),W.selection_scores(x[3:],1,'random')])
    assert torch.equal(whole,split) and torch.equal(state,torch.random.get_rng_state())
    assert (whole.topk(2,dim=1).indices[:,0]!=whole.topk(2,dim=1).indices[:,1]).all()
    z=torch.randn(7,13,64)
    W.VARIANT='nopeak';pool=W.M.PeakPreservingPool(64,peak_weight=.1,delta_ili_idx=1)
    W.M.peak_features=W.peak_features
    a=torch.softmax((pool.q.expand(7,-1,-1)@pool.proj(z).transpose(1,2))/64**.5,-1)
    torch.testing.assert_close(pool(z,x_patches=x),.9*(a@z).squeeze(1))
    lm=W.BASE_CONFIG(protocol='P1b_realtime').lag_map
    counts=[]
    for f in W.B.T.make_folds(nested=True):
        for age in W.B.T.AGE_GROUPS:
            ref=W.BASE_FD(f,age,seq_len=16,lag_map=lm)
            p0=W.BASE_FD(f,age,seq_len=16,lag_map={});p0.max_lag=1
            for split_name in ['train','val','cal','test']:
                a,_,y=ref.windows(split_name);b,_,yy=p0.windows(split_name)
                np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(y,yy)
                for h in range(1,5):
                    ra,rt=ref.test_targets(h,split_name);pa,pt=p0.test_targets(h,split_name)
                    np.testing.assert_array_equal(ra,pa);np.testing.assert_array_equal(rt,pt)
                counts.append(dict(fold=f.fold_id,age_group=age,split=split_name,n_windows=len(a)))
    pd.DataFrame(counts).to_csv(HERE/'cohort_preflight.csv',index=False)
    dump(HERE/'controls.json',dict(passed=True,p0_same_korean_training_validation_calibration_test_keys=True,
        random_batch_invariant=True,random_does_not_consume_training_rng=True,nopeak_attention_coefficient=.9,
        nopeak_removes_both_selected_paths=True,created=now()))
    print('Preflight controls passed.')

if __name__=='__main__':main()
