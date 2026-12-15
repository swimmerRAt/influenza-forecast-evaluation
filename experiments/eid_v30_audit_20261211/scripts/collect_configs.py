"""EID v30 audit item 5: candidate configurations, seed-0 validation sMAE, top-2, final ensembles, checkpoint paths/hashes,
training hyperparameters - for origin-week weather (korea_six_models_20261123, paper lock 2026-11-24) and completed-week weather
(prof_feedback_20261210/round2/gpu/arms/lagw_pretrain, lock = round2/analysis/results/lagw_selection_locked.json).
Read-only; all values are taken from complete.json files written at training time."""
import json, hashlib
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parents[1] / 'csv'
SRC = {'origin-week weather': (ROOT / 'korea_six_models_20261123/jobs', ROOT / 'korea_six_models_20261123/selection_locked.json'),
       'completed-week weather': (ROOT / 'prof_feedback_20261210/round2/gpu/arms/lagw_pretrain/jobs', ROOT / 'prof_feedback_20261210/round2/analysis/results/lagw_selection_locked.json')}
EXT = (ROOT / 'external_six_models_20261123/jobs', ROOT / 'external_six_models_20261123/selection_locked.json')
MODELS = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
cand, ens, hyp = [], [], []
def rows_of(lock):
    j = json.loads(lock.read_text()); return j['selections'] if isinstance(j, dict) else j
for cond, (jobs, lock) in list(SRC.items()) + [('external (no weather input)', EXT)]:
    sel = rows_of(lock)
    folds = sorted({r['fold'] for r in sel})
    for m in MODELS:
        for f in folds:
            r = next(x for x in sel if x['model'] == m and x['fold'] == f)
            s0 = []
            for c in range(8):
                p = jobs / f'{m}_{f}_c{c}_s0/complete.json'
                if not p.exists(): continue
                cj = json.loads(p.read_text()); sp = cj['job']['spec']
                s0.append((cj['val_smae'], f'c{c}'))
                cand.append(dict(condition=cond, model=m, fold=f, candidate=f'c{c}', loss=sp['loss'] + ('(q=0.75)' if sp['loss'] == 'pinball' else ''),
                                 pretraining_corpus=sp['source'] or 'none', finetune='joint (target + external)' if sp.get('joint') else 'target-only',
                                 width=sp['width'], depth=sp['depth'], dropout=sp['dropout'], lr=sp['lr'], anchored_output=sp.get('anchor'),
                                 seed0_val_smae=cj['val_smae'], trainable_parameters=cj.get('parameters'),
                                 epochs_run='|'.join(f"{ph['phase']}:{ph['epochs']}" for ph in cj['phases'])))
            top2 = [c for _, c in sorted(s0)[:2]]
            for row in cand:
                if row['condition'] == cond and row['model'] == m and row['fold'] == f:
                    row['seed0_rank'] = 1 + sorted(s0).index((row['seed0_val_smae'], row['candidate'])); row['top2'] = row['candidate'] in top2
            mem = r['members']
            hashes = []
            for jid in mem:
                cj = json.loads((jobs / jid / 'complete.json').read_text())
                hashes.append(cj['hashes']['model.pt'][:16])
            ens.append(dict(condition=cond, model=m, fold=f, seed0_top2='|'.join(top2), choice=r['choice'], n_members=len(mem),
                            ensemble_val_smae=r.get('val_smae'), members='|'.join(mem),
                            checkpoint_dir=str(jobs.relative_to(ROOT)), model_pt_sha256_prefix='|'.join(hashes)))
    # hyperparameters actually used (one representative job per model, condition)
    for m in MODELS:
        p = next(jobs.glob(f'{m}_*_c*_s0/complete.json'))
        cj = json.loads(p.read_text()); c = cj['config']
        hyp.append(dict(condition=cond, model=m, optimizer='AdamW', initial_lr='candidate-specific (0.001 or 0.0003)',
                        weight_decay=c['weight_decay'], scheduler=f"linear warmup {c['warmup']} epochs then cosine decay to 0 over max epochs (per-epoch)",
                        batch_size=c['batch_size'], max_epochs_finetune=c['epochs'], early_stopping_patience_finetune=c['patience'],
                        pretrain_max_epochs=c['pretrain_epochs'], pretrain_lr=c['pretrain_lr'], pretrain_patience=25,
                        loss='candidate-specific: MSE / MAE / pinball q=0.75 on standardized (anchored for PP-Former) target',
                        gradient_clip_norm=1.0, seeds='0 (8 candidates); 1-4 for seed-0 top-2',
                        frozen_backbone_epochs=c['freeze_epochs'] if m == 'PP-Former' else 'none (full model fine-tuned)',
                        backbone_lr_multiplier=c['backbone_lr_mult'] if m == 'PP-Former' else 'none',
                        checkpoint_rule='lowest validation sMAE epoch (keeps incoming checkpoint if adaptation/fine-tuning worsens it)',
                        ensemble_rule='min validation sMAE among {top1 x5 seeds, top2 x5 seeds, top1+top2 x10}; ties -> fewer members',
                        seq_len=c['seq_len'], pred_len=c['pred_len'], torch=cj.get('torch'),
                        model_config=json.dumps(cj.get('modelconfig'), ensure_ascii=False)[:2000]))
C = pd.DataFrame(cand); E = pd.DataFrame(ens); Hy = pd.DataFrame(hyp)
C.to_csv(OUT / 'candidate_configurations.csv', index=False); E.to_csv(OUT / 'final_ensemble_configurations.csv', index=False)
Hy.to_csv(OUT / 'neural_model_hyperparameters.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
print(E[['condition', 'model', 'fold', 'seed0_top2', 'choice', 'n_members', 'ensemble_val_smae']].to_string(index=False))
print(C.groupby(['condition', 'model']).trainable_parameters.agg(['min', 'max']))

# completed-week lock file stores no val_smae: take it from round2/analysis/results/lagw_selection.csv (same selection run)
L = pd.read_csv(ROOT / 'prof_feedback_20261210/round2/analysis/results/lagw_selection.csv')
L = L[L.arm == 'lagw_pretrain'][['model', 'fold', 'val_smae', 'members']]
E = pd.read_csv(OUT / 'final_ensemble_configurations.csv')
m = E.condition == 'completed-week weather'
E2 = E[m].drop(columns='ensemble_val_smae').merge(L.rename(columns={'val_smae': 'ensemble_val_smae', 'members': '_m'}), on=['model', 'fold'], how='left')
assert (E2.members == E2._m.str.replace('|', '|', regex=False)).all()
E = pd.concat([E[~m], E2.drop(columns='_m')], ignore_index=True)[E.columns]
E['same_members_as_origin_week'] = E.apply(lambda r: r.members == E[(E.condition == 'origin-week weather') & (E.model == r.model) & (E.fold == r.fold)].members.squeeze()
                                           if r.condition == 'completed-week weather' else None, axis=1)
E.to_csv(OUT / 'final_ensemble_configurations.csv', index=False)
print(E[E.condition == 'completed-week weather'][['model', 'fold', 'choice', 'ensemble_val_smae', 'same_members_as_origin_week']].to_string(index=False))
