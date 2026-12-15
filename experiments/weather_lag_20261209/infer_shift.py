"""Inference-only sensitivity (no retraining): locked paper weights, weather inputs shifted to the last
completed week (t-1) at prediction time only. Upper-bound check of the weather fix. Usage: infer_shift.py <model>"""
import importlib.util, sys
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; P = H.parent
name = sys.argv[1]
spec = importlib.util.spec_from_file_location('pk', P / 'forecast_2026_27_20261209/tools/predict_korea.py')
pk = importlib.util.module_from_spec(spec); spec.loader.exec_module(pk)
import protocol as PR
orig = PR.lag_map_of
import json
sel = [s for s in json.loads((pk.KS / 'selection_locked.json').read_text())['selections'] if s['model'] == name]
folds = {f.fold_id: f for f in pk.T.make_folds(nested=True)}
out = H / 'results/infer_shift'; out.mkdir(parents=True, exist_ok=True)
R = []
for s in sel:
    members = [pk.load_member(m) for m in s['members']]
    for cond in ['paper', 'shift']:
        PR.lag_map_of = orig if cond == 'paper' else (lambda n: PR._lag_map(1, 1, 1))
        assert members[0][1].lag_map.get('avg_temp', 0) == (cond == 'shift')
        pk.use_panel(pk.KS / 'inputs/kr_weekly_panel.csv')
        R.append(pk.predict(folds[s['fold']], members, 'retro').assign(fold=s['fold'], cond=cond))
        if s['fold'] == 'F5':
            pk.use_panel(P / 'forecast_2026_27_20261209/data/kr_weekly_panel_ext.csv')
            R.append(pk.predict(pk.fold_with_test(2026)[1], members, 'retro').assign(fold='2026-27', cond=cond))
d = pd.concat(R).assign(model=name)
d[[c for c in d.columns if not c.startswith('member')]].to_csv(out / f'{name}.csv', index=False)
print(name, len(d), flush=True)
