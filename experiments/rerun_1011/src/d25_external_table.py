"""원고 표 8 대체 — 외부 18개국, 새 제안 구성(교차변수 어텐션 제거) 기준.
국가 단위: 시드·호라이즌 평균 → 국가 쌍대 t검정, Holm은 지표 안에서 비교군 전체."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent))
from train import RES

a = pd.read_csv(RES / "external_pa_p1b_all.csv")
b = pd.read_csv(RES / "external_pa_p1b_nocross.csv")
c = pd.read_csv(RES / "external_classical_p1b.csv")
d = pd.concat([a, b, c], ignore_index=True)
d = d[d.condition.isin(["A_mse", "baseline"]) | d.model.str.contains("anchor")]
d["abs_bias"] = d.high_bias_z.abs()
MODELS = ["peakaware_nocross_pre", "peakaware_nocross", "lstm_pre", "lstm", "dlinear_pre", "dlinear",
          "ridge_anchor_tuned", "lightgbm_anchor_tuned"]
MET = ["mae_z", "rec_mfar", "auc", "abs_bias"]
g = d[d.model.isin(MODELS)].groupby(["model", "country"])[MET].mean()
T = g.groupby("model").mean().loc[MODELS]
print(T.round(3).to_string())
ours = "peakaware_nocross_pre"
rows = []
for m in MODELS[1:]:
    for k in MET:
        x = g.loc[ours][k]; y = g.loc[m][k]
        j = x.dropna().index.intersection(y.dropna().index)
        diff = x[j] - y[j]
        better = (diff < 0) if k in ("mae_z", "abs_bias") else (diff > 0)
        rows.append(dict(comparator=m, metric=k, n=len(j), delta=diff.mean(),
                         p=stats.ttest_rel(x[j], y[j]).pvalue, better=f"{int(better.sum())}/{len(j)}"))
R = pd.DataFrame(rows)
R["p_holm"] = R.groupby("metric").p.transform(lambda p: multipletests(p, method="holm")[1])
T.to_csv(RES / "d25_external_table.csv"); R.to_csv(RES / "d25_external_tests.csv", index=False)
print(R.round(4).to_string(index=False))
