"""Controlled local/pooled selection using fixed 69-system candidates.

No historical artifact is modified. Run --worker MODEL in isolated processes
because the official architecture repositories have overlapping module names.
"""
import os
for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[name] = '1'
import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'korea_six_models_20261123'
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
FOLDS = ['F2', 'F3', 'F4', 'F5']
NEURAL = ['PP-Former', 'PatchTST', 'TimeBridge', 'TimeMixer', 'ModernTCN', 'iTransformer']
MODELS = NEURAL + ['Ridge-AT', 'GBM-AT', 'GBM-tuned', 'Persistence']
PRIMARY = ['PP-Former', 'Ridge-AT', 'GBM-AT', 'PatchTST']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False, default=str) + '\n')


def now():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()


def score(d):
    e = d.assign(ae=(d.y_pred-d.y_true).abs()/d.sd)
    return float(e.groupby(['fold', 'age_group', 'horizon']).ae.mean().groupby('fold').mean().mean())


def sorted_frame(d):
    assert not d.duplicated(KEY).any()
    assert np.isfinite(d[['y_true', 'y_pred', 'sd']]).all().all()
    assert (d.sd > 0).all()
    return d.sort_values(KEY).reset_index(drop=True)


def same_reference(a, b):
    pd.testing.assert_frame_equal(a[KEY], b[KEY])
    np.testing.assert_allclose(a[['y_true', 'sd']], b[['y_true', 'sd']], rtol=0, atol=1e-10)


def imports():
    sys.path[:0] = [str(SOURCE), str(SOURCE/'dependencies'), str(SOURCE/'source')]
    import train as T
    import dataset as D
    D.PANEL = SOURCE/'inputs/kr_weekly_panel.csv'
    T.DEVICE = os.environ.get('L3_DEVICE', 'cpu')
    return T, D


def select(model, validation, specs, provenance):
    out = HERE/'models'/model
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in FOLDS:
        reference = None
        for c in sorted(specs):
            d = sorted_frame(validation[(f, c)])
            assert set(d.split) == {'val'} and set(d.fold) == {f}
            if reference is not None:
                same_reference(d, reference)
            reference = d
            rows.append(dict(model=model, fold=f, candidate=c, val_smae=score(d), n=len(d)))
    table = pd.DataFrame(rows)
    table.to_csv(out/'validation_scores.csv', index=False)
    local = {f: g.sort_values(['val_smae', 'candidate']).iloc[0].candidate
             for f, g in table.groupby('fold')}
    pooled_scores = table.groupby('candidate').val_smae.mean()
    pooled = sorted(pooled_scores.index, key=lambda c: (pooled_scores[c], c))[0]
    lock = dict(created=now(), model=model, specs=specs, local=local,
                pooled={f: pooled for f in FOLDS}, pooled_scores=pooled_scores.to_dict(),
                provenance=provenance, seed=0,
                protocol_sha256=sha(HERE/'PROTOCOL_KO.md'), code_sha256=sha(__file__))
    dump(out/'selection_locked.json', lock)
    print(model, 'selection locked', local, 'pooled', pooled, flush=True)
    return lock


def fixed_test(d):
    expected = pd.read_csv(SOURCE/'summary/fixed_test_keys.csv')
    actual = d.merge(expected, on=KEY, how='inner', validate='one_to_one')
    assert len(actual) == 4690
    pd.testing.assert_frame_equal(sorted_frame(actual)[KEY], expected.sort_values(KEY).reset_index(drop=True)[KEY])
    return sorted_frame(actual)


def finish(model, lock, predictions, audits):
    out = HERE/'models'/model
    frames = []
    rows = []
    for mode in ['local', 'pooled']:
        d = fixed_test(pd.concat([predictions[(f, lock[mode][f])] for f in FOLDS], ignore_index=True))
        if frames:
            same_reference(d, frames[0])
        d['mode'] = mode
        d['model'] = model
        d['candidate'] = d.fold.map(lock[mode])
        frames.append(d)
        for f in FOLDS:
            g = d[d.fold == f]
            rows.append(dict(model=model, mode=mode, fold=f, smae=score(g), n=len(g), candidate=lock[mode][f]))
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(out/'test_predictions.csv', index=False)
    pd.DataFrame(rows).to_csv(out/'season_scores.csv', index=False)
    dump(out/'verification.json', dict(passed=True, model=model, points_per_mode=4690,
        checks=audits, selection_sha256=sha(out/'selection_locked.json'), predictions_sha256=sha(out/'test_predictions.csv')))
    print(model, 'COMPLETE', {m:score(g) for m,g in pred.groupby('mode')}, flush=True)


def neural(model):
    T, D = imports()
    import torch
    from adapters import Official
    from plan import candidates
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = T.DEVICE
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    ids = ['c0', 'c2', 'c4', 'c6'] if model == 'PP-Former' else ['c0', 'c1', 'c4', 'c5']
    specs = {s['candidate']:s for s in candidates(model) if s['candidate'] in ids}
    assert len(specs) == 4
    assert all(s['source'] == 'big' for s in specs.values()) if model == 'PP-Former' else True
    validation, paths, provenance = {}, {}, {}
    for f in FOLDS:
        for c in ids:
            p = SOURCE/'jobs'/f'{model}_{f}_{c}_s0'
            meta = json.loads((p/'complete.json').read_text())
            assert not meta['smoke'] and meta['job']['spec'] == specs[c]
            for name, digest in meta['hashes'].items():
                assert sha(p/name) == digest, str(p/name)
            validation[f,c] = pd.read_csv(p/'validation.csv')
            paths[f,c] = p
            provenance[f'{f}_{c}'] = dict(path=str(p.relative_to(ROOT)), hashes=meta['hashes'])
    lock = select(model, validation, specs, provenance)
    predictions, audits = {}, []
    folds = {f.fold_id:f for f in T.make_folds(nested=True)}
    for f,c in sorted(set((f,lock[mode][f]) for mode in ['local','pooled'] for f in FOLDS)):
        p = paths[f,c]
        saved = torch.load(p/'model.pt', map_location='cpu', weights_only=False)
        cfg = T.TrainConfig(**saved['config'])
        fds = [(i,T.FoldData(folds[f],a,seq_len=16,lag_map=cfg.lag_map)) for i,a in enumerate(T.AGE_GROUPS)]
        sc = T.Scaler.__new__(T.Scaler)
        sc.__dict__.update(saved['scaler'])
        if model == 'PP-Former':
            net,_ = T.build_model(cfg, saved['modelconfig'], saved['n_groups'], T.FEATURES)
        else:
            net = Official(model, specs[c]).to(device)
        net.load_state_dict(saved['state'])
        net.eval()
        rows=[]
        for split in ['val','test']:
            for ai,fd in fds:
                for h in range(1,5):
                    origins,targets=fd.test_targets(h,split)
                    xx=fd.window_at(origins);aa=np.full(len(xx),ai,int);ys=[]
                    with torch.no_grad():
                        for i in range(0,len(xx),128):
                            x=torch.as_tensor(sc.tx(xx[i:i+128],aa[i:i+128]),dtype=torch.float32,device=device)
                            a=torch.as_tensor(aa[i:i+128],dtype=torch.long,device=device)
                            yp=net(T.patchify(x,cfg.patch_len,cfg.stride),a) if model=='PP-Former' else net(x,a)
                            ys.append(yp.cpu().numpy())
                    pp=np.clip(sc.inv_y(np.concatenate(ys),aa,xx)[:,h-1],0,2*np.max(fd.y_train))
                    rows.extend(dict(fold=f,split=split,age_group=fd.age,horizon=h,
                        date=str(pd.Timestamp(fd.dates[j]).date()),y_true=float(fd.y[j]),
                        y_pred=float(v),sd=float(np.std(fd.y_train))+1e-8)
                        for j,v in zip(targets,pp))
        d=pd.DataFrame(rows)
        cpu=sorted_frame(d[d.split=='val']); gpu=sorted_frame(validation[f,c])
        same_reference(cpu,gpu)
        max_diff=float(np.max(np.abs(cpu.y_pred-gpu.y_pred)))
        score_diff=abs(score(cpu)-score(gpu))
        assert max_diff <= 1e-3 and score_diff <= 1e-5, (model,f,c,max_diff,score_diff)
        audits.append(dict(fold=f,candidate=c,device=device,replay_max_abs=max_diff,replay_smae_diff=score_diff))
        predictions[f,c]=d[d.split=='test'].copy()
        print(model,f,c,'inference checked',max_diff,flush=True)
    finish(model,lock,predictions,audits)


def classical(model):
    T,D=imports()
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0,str(ROOT/'validation_1110/vendor'))
    from lightgbm import LGBMRegressor
    if model=='Ridge-AT':
        specs={f'c{i}':dict(alpha=a) for i,a in enumerate([.1,1,10,100])}
    elif model=='Persistence':
        specs={'c0':{}}
    else:
        settings=[(100,.05,7,20),(300,.05,15,10),(300,.03,31,10),(800,.01,31,20)]
        specs={f'c{i}':dict(n_estimators=n,learning_rate=lr,num_leaves=l,min_child_samples=mc,
                          reg_lambda=1,random_state=0,n_jobs=1,verbosity=-1)
               for i,(n,lr,l,mc) in enumerate(settings)}
    anchor=model in ['Ridge-AT','GBM-AT']
    cfg=T.TrainConfig(protocol='P1b_realtime',nested_folds=True)
    validation={}; models={}; fds={}; provenance={}
    out=HERE/'models'/model
    out.mkdir(parents=True,exist_ok=True)
    for fold in T.make_folds(nested=True):
        f=fold.fold_id
        fds[f]=[T.FoldData(fold,a,seq_len=16,lag_map=cfg.lag_map) for a in T.AGE_GROUPS]
        for c,params in specs.items():
            cache=out/f'{f}_{c}.pkl'
            if cache.exists():
                item=pickle.loads(cache.read_bytes())
                assert item['spec']==params and item['code_sha256']==sha(__file__)
                models[f,c]=item['models']; validation[f,c]=item['validation']
                continue
            rows=[]; fitted={}
            for fd in fds[f]:
                _,X,Y=fd.windows('train')
                xi=fd.features.index('ili'); flat=X.reshape(len(X),-1)
                scaler=StandardScaler().fit(flat); Xt=scaler.transform(flat)
                for h in range(1,5):
                    origins,targets=fd.test_targets(h,'val'); xv=fd.window_at(origins)
                    if model=='Persistence':
                        estimator=None; yp=xv[:,-1,xi]
                    else:
                        y=Y[:,h-1]-(X[:,-1,xi] if anchor else 0)
                        estimator=(Ridge(**params) if model=='Ridge-AT' else LGBMRegressor(**params))
                        estimator.fit(Xt,y)
                        yp=estimator.predict(scaler.transform(xv.reshape(len(xv),-1)))+(xv[:,-1,xi] if anchor else 0)
                    yp=np.clip(yp,0,2*np.max(fd.y_train))
                    fitted[fd.age,h]=(scaler,estimator)
                    rows.extend(dict(fold=f,split='val',age_group=fd.age,horizon=h,
                        date=str(pd.Timestamp(fd.dates[j]).date()),y_true=float(fd.y[j]),y_pred=float(v),
                        sd=float(np.std(fd.y_train))+1e-8) for j,v in zip(targets,yp))
            models[f,c]=fitted;validation[f,c]=pd.DataFrame(rows)
            cache.write_bytes(pickle.dumps(dict(spec=params,models=fitted,validation=validation[f,c],code_sha256=sha(__file__))))
            print(model,f,c,'validation ready',flush=True)
    for p in out.glob('*.pkl'):provenance[p.name]=sha(p)
    lock=select(model,validation,specs,provenance)
    preds={}
    for f,c in sorted(set((f,lock[mode][f]) for mode in ['local','pooled'] for f in FOLDS)):
        rows=[]
        for fd in fds[f]:
            xi=fd.features.index('ili')
            for h in range(1,5):
                origins,targets=fd.test_targets(h,'test');x=fd.window_at(origins)
                scaler,estimator=models[f,c][fd.age,h]
                yp=x[:,-1,xi] if model=='Persistence' else estimator.predict(scaler.transform(x.reshape(len(x),-1)))+(x[:,-1,xi] if anchor else 0)
                yp=np.clip(yp,0,2*np.max(fd.y_train))
                rows.extend(dict(fold=f,split='test',age_group=fd.age,horizon=h,
                    date=str(pd.Timestamp(fd.dates[j]).date()),y_true=float(fd.y[j]),y_pred=float(v),
                    sd=float(np.std(fd.y_train))+1e-8) for j,v in zip(targets,yp))
        preds[f,c]=pd.DataFrame(rows)
    finish(model,lock,preds,[dict(train_only_fit=True,candidates=len(specs),seed=0)])


def initialize():
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    for name,digest in manifest['hashes'].items():
        assert sha(SOURCE/name)==digest, name
    corpus=pd.read_csv(SOURCE/'inputs/pretrain_big.csv')
    assert corpus.country.nunique()==69
    summary=[]
    for f in FOLDS:
        audit=pd.read_csv(SOURCE/'jobs'/f'PP-Former_{f}_c0_s0/source_split_audit.csv')
        summary.append(dict(fold=f,corpus_systems=69,training_systems=int(audit.loc[audit.n_train>0,'country'].nunique()),
            source_validation_systems=int(audit.loc[audit.n_val>0,'country'].nunique())))
    dump(HERE/'manifest.json',dict(created=now(),source_manifest_sha256=sha(SOURCE/'manifest.json'),
        source_hashes_checked=len(manifest['hashes']),protocol_sha256=sha(HERE/'PROTOCOL_KO.md'),
        code_sha256=sha(__file__),corpus_sha256=sha(SOURCE/'inputs/pretrain_big.csv'),corpus_audit=summary,
        pp_default=dict(source='big',corpus_systems=69,candidates=['c0','c2','c4','c6'],seed=0,calibration=False),
        models=MODELS,primary_models=PRIMARY))
    print('Manifest verified',summary,flush=True)


def summarize():
    frames=[]; checks=[]; rows=[]
    for m in MODELS:
        folder=HERE/'models'/m
        check=json.loads((folder/'verification.json').read_text())
        assert check['passed'] and sha(folder/'test_predictions.csv')==check['predictions_sha256']
        assert sha(folder/'selection_locked.json')==check['selection_sha256']
        d=pd.read_csv(folder/'test_predictions.csv')
        a=sorted_frame(d[d['mode']=='local']);b=sorted_frame(d[d['mode']=='pooled'])
        if frames:same_reference(a,sorted_frame(frames[0][frames[0]['mode']=='local']))
        same_reference(a,b)
        if m=='Persistence':np.testing.assert_array_equal(a.y_pred,b.y_pred)
        va,vb=score(a),score(b)
        rows.append(dict(model=m,local_smae=va,pooled_smae=vb,delta=vb-va,n=4690,
                         changed_folds=int((a.groupby('fold').candidate.first()!=b.groupby('fold').candidate.first()).sum())))
        frames.append(d);checks.append(check)
    result=pd.DataFrame(rows)
    result.to_csv(HERE/'comparison.csv',index=False)
    pd.concat(frames,ignore_index=True).to_csv(HERE/'paired_predictions.csv',index=False)
    pd.concat([pd.read_csv(HERE/'models'/m/'season_scores.csv') for m in MODELS]).to_csv(HERE/'season_scores.csv',index=False)
    dump(HERE/'verification.json',dict(passed=True,created=now(),models=len(MODELS),points_per_model_per_mode=4690,
        equal_keys_targets_sd=True,persistence_delta_zero=True,checks=checks))
    print(result.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=MODELS);p.add_argument('--initialize',action='store_true');p.add_argument('--summarize',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    os.environ['L3_DEVICE']=a.device
    if a.initialize:initialize()
    elif a.summarize:summarize()
    elif a.worker:(neural if a.worker in NEURAL else classical)(a.worker)
    else:p.error('choose --initialize, --worker MODEL or --summarize')
