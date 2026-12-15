"""Prospectively fixed search budget for this retrospective comparison."""
MODELS = ['PP-Former','PatchTST','TimeBridge','TimeMixer','ModernTCN','iTransformer']
FOLDS = ['TW','CH','UK','FR','PT']
SEEDS = [0,1,2,3,4]


def candidates(model):
    if model == 'PP-Former':
        return [dict(candidate=f'c{i}',width=64,depth=3,
                     dropout=.3 if i<4 else .1,
                     lr=.001 if i<4 else .0003,
                     loss='pinball' if i<4 else 'mae',
                     source='big' if i%4 in (0,2) else 'bignh',
                     joint=i%4 in (2,3),anchor=True)
                for i in range(8)]
    settings = [
        (64,2,.1,.001,'mse',None),
        (64,2,.1,.0003,'mae',None),
        (64,2,.3,.001,'pinball',None),
        (128,3,.1,.0003,'mae',None),
        (64,2,.1,.001,'mae','big'),
        (64,2,.3,.0003,'mse','big'),
        (64,2,.1,.001,'mae','bignh'),
        (128,2,.3,.0003,'pinball','bignh')]
    return [dict(candidate=f'c{i}',width=w,depth=dep,dropout=dr,lr=lr,
                 loss=loss,source=src,joint=False,anchor=False)
            for i,(w,dep,dr,lr,loss,src) in enumerate(settings)]


def job(model,fold,spec,seed):
    return dict(id=f'{model}_{fold}_{spec["candidate"]}_s{seed}',
                model=model,fold=fold,spec=spec,seed=seed)


def tuning_jobs():
    # Target-only candidates run first across all architectures, allowing
    # failures in an official implementation to surface promptly.
    return [job(m,f,c,0) for i in range(8) for f in FOLDS for m in MODELS
            for c in candidates(m) if c['candidate']==f'c{i}']
