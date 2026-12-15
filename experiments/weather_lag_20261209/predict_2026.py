"""2026-27 F5 forecasts from the retrained F5 ensembles (cond = lag | nolag), same loop as
forecast_2026_27_20261209/tools/predict_korea.py. Usage: predict_2026.py <cond> <model>  (one model per process)."""
import importlib.util, sys
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent; P = H.parent
cond, name = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('pk', P / 'forecast_2026_27_20261209/tools/predict_korea.py')
pk = importlib.util.module_from_spec(spec); spec.loader.exec_module(pk)
import protocol as PR
if cond == 'lag':
    PR.lag_map_of = lambda n: PR._lag_map(1, 1, 1)
pk.KS = H / 'arms' / f'reference_{cond}'          # load_member reads KS/jobs/<member>/model.pt
members = [pk.load_member(m) for m in pk.SEL[name]['members']]
assert members[0][1].lag_map.get('avg_temp', 0) == (1 if cond == 'lag' else 0)
f5, f26 = pk.fold_with_test(2026)
pk.use_panel(P / 'forecast_2026_27_20261209/data/kr_weekly_panel_ext.csv')
out = H / 'results' / 'f5_2026'; out.mkdir(parents=True, exist_ok=True)
d = pk.predict(f26, members, 'retro').assign(model=name, cond=cond)
d[[c for c in d.columns if not c.startswith('member')]].to_csv(out / f'retro_{cond}_{name}.csv', index=False)
print(name, cond, len(d))
