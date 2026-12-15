"""1012 풀링 상수 민감도 (논문 VI-D). 절제표(d25_ablation·eval_1006.ablation_peak)와 같은 기준·평가점·지표.
기준 d3_nocross A_mse 시드 0-2; 상수 하나씩 변경. 결과로 상수를 바꾸지 않는다."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, d25_ablation as A
from train import RES
CELL = A.CELL
ROWS = [("reference (0.73/0.27, λ=0.1, μ=0.03)", "d3_nocross"), ("λ = 0.05", "ps_lam005"), ("λ = 0.2", "ps_lam020"),
        ("μ = 0", "ps_mu000"), ("μ = 0.1", "ps_mu010"), ("rank weights 0.5/0.5", "ps_rankeq"), ("top-1 token only", "ps_top1")]
out, pick, ctx = R.build(A.PROTO)
te = out[out.split == "test"]; keep = R._common_keep(te[te.model_id.isin(R._full_season_models(te))])
S = {}
for name, v in ROWS:
    e = A.load(v); e = e[pd.MultiIndex.from_frame(e[CELL]).isin(keep)]
    cells = []
    for (f, a, h), g in e.sort_values(CELL).groupby(["fold", "age_group", "horizon"]):
        y, p = g.y_true.values, g.y_pred.values; c = ctx[(f, a)]; hi = y >= c["high"]
        cells.append(dict(fold=f, ae=np.mean(np.abs(p - y)) / c["sd"], pie=abs(p.max() - y.max()) / max(y.max(), 1e-8),
                          pte=abs(int(np.argmax(p)) - int(np.argmax(y))), hb=np.mean((p - y)[hi]) / c["sd"] if hi.any() else np.nan))
    S[name] = pd.DataFrame(cells).groupby("fold").mean()
ref = S[ROWS[0][0]]; rows = []
for name, _ in ROWS:
    s = S[name]; r = dict(setting=name)
    for m in ["ae", "pie", "pte", "hb"]:
        r[m] = s[m].mean()
        if s is not ref:
            d = s[m] - ref[m]; r[f"d_{m}"] = d.mean(); r[f"p_{m}"] = stats.ttest_rel(s[m], ref[m]).pvalue
            r[f"worse_{m}"] = int(((d > 0) if m != "hb" else (d < 0)).sum())
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(RES / "poolsens_1012.csv", index=False); print(T.round(3).to_string(index=False))
