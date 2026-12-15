"""D25 새 제안 구성 기준 구성요소 제거 표 (원고 표 6 대체).

기준  peakaware_d3_nocross, A_mse, 시드 0·1·2 앙상블 (제거판과 같은 조건)
평가  rank_p1b 공정 공통점(D27), 시즌 평균 → 시즌 쌍대 t검정(n=4)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R
from train import RES

PROTO = "P1b_realtime"
ROWS = [("reference", "d3_nocross"),
        ("anchored decoding", "d3_nocross_noanchor"),
        ("pooling switch (peak residual retained)", "d3_nocross_nopool"),
        ("multinational pretraining", "d3_nocross_nopre"),
        ("multi-scale patch embedding", "d3_coreonly")]
CELL = ["fold", "age_group", "horizon", "date"]


def load(v):
    parts = [pd.read_csv(f) for f in RES.glob(f"preds_losszoo_{PROTO}_s2_{v}*.csv")
             if f.stem.split(f"s2_{v}")[1] in ("", "_b", "_s34a", "_s34b")]
    d = pd.concat(parts)
    d = d[(d.condition == "A_mse") & d.seed.isin([0, 1, 2]) & (d.split == "test")]
    assert d.seed.nunique() == 3, (v, d.seed.unique())
    d["date"] = R._dates(d.date)
    return d.groupby(CELL).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index()


if __name__ == "__main__":
    out, pick, ctx = R.build(PROTO)
    te = out[out.split == "test"]
    te = te[te.model_id.isin(R._full_season_models(te))]
    keep = R._common_keep(te)
    S = {}
    for name, v in ROWS:
        e = load(v)
        e = e[pd.MultiIndex.from_frame(e[CELL]).isin(keep)]
        e["ae"] = R._aez(e, ctx)
        S[name] = e.groupby("fold").ae.mean()
        print(f"{name:30s} 점 {len(e)}")
    ref = S["reference"]
    rows = []
    for name, _ in ROWS:
        s = S[name]; d = s - ref
        p = stats.ttest_rel(s, ref).pvalue if name != "reference" else np.nan
        rows.append(dict(component_removed=name, mae_z=s.mean(), delta=d.mean(), p=p,
                         seasons_worse=f"{int((d > 0).sum())}/4",
                         **{f"mae_z_{k}": v for k, v in s.items()}))
    T = pd.DataFrame(rows)
    T.to_csv(RES / "d25_ablation.csv", index=False)
    print(T.round(4).to_string(index=False))
