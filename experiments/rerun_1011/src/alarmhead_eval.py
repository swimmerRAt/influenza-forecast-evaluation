"""D17 실험 3 — 보조 경보 분류 헤드의 평가.

선택 규칙(사전등록): **튜닝 시즌의 경보 AUC**가 높은 가중치를 고른다. 테스트는 선택 후 한 번만 본다.
비교 기준은 같은 시드(0·1·2)로 학습한 최종 설정 peakaware_d3_amp이다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

SEEDS = (0, 1, 2)
CANDS = ["peakaware_alarm03", "peakaware_alarm10"]
BASE = "peakaware_d3_amp"


def _load(proto="P1_realtime"):
    parts = []
    for f in sorted(RES.glob(f"preds_losszoo_{proto}*.csv")):
        d = pd.read_csv(f, parse_dates=["date"])
        d = d[d.family.isin(CANDS + [BASE]) & (d.condition == "A_mse") & d.seed.isin(SEEDS)]
        if len(d):
            parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    # 시드 평균 앙상블 (모든 계열 동일 규칙)
    K = ["family", "condition", "fold", "age_group", "horizon", "target_idx", "split"]
    e = d.groupby(K).agg(date=("date", "first"), y_true=("y_true", "first"),
                         y_pred=("y_pred", "mean"), k=("seed", "nunique")).reset_index()
    return e[e.k == len(SEEDS)].drop(columns="k").assign(seed=0)


def alarm_auc(g, ctx):
    """셀(시즌×연령×호라이즌) 내부 경보 AUC의 평균 — 임계 전이와 무관한 판별력."""
    v = []
    for _, s in g.groupby(["fold", "age_group", "horizon"]):
        thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(s.fold, s.age_group)])
        lab = s.y_true.values >= thr
        if lab.std() == 0 or len(lab) < 8:
            continue
        v.append(roc_auc_score(lab, s.y_pred.values))
    return float(np.mean(v)) if v else np.nan


def main(proto="P1_realtime"):
    ctx = E._fold_ctx()
    e = _load(proto)
    print("계열별 행수:", e.groupby("family").size().to_dict())

    # ---- 1단계: 선택 (튜닝 시즌만 사용) ----
    val = e[e.split == "val"]
    sel = {f: alarm_auc(g, ctx) for f, g in val.groupby("family")}
    print("\n=== 선택 단계: 튜닝 시즌 경보 AUC (테스트 미사용) ===")
    for f, a in sorted(sel.items(), key=lambda x: -x[1]):
        print(f"  {f:22s} {a:.4f}" + ("   <- 참고(기준선)" if f == BASE else ""))
    pick = max(CANDS, key=lambda f: sel.get(f, -1))
    print(f"\n선택된 경보 헤드 가중치: {pick}")

    # ---- 2단계: 테스트 1회 ----
    keep = e[e.family.isin([pick, BASE])].copy()
    keep["condition"] = "A_mse@ens3"
    M = E.seed_table(keep, ctx, by_season=True)
    C = E.cell_table(keep, ctx)
    ca = C.groupby(["family", "fold"])[["mae_z", "high_bias_z", "pte"]].mean().reset_index()
    M = M.merge(ca, on=["family", "fold"], how="left", suffixes=("", "_c"))
    cols = ["mae_z", "rec_mfar", "far_mfar", "prec_mfar", "auc_cell", "pte"]
    rank = M.groupby("family")[cols].mean()
    print("\n=== 테스트 시즌 평균 (4시즌) ===")
    print(rank.round(4).to_string())

    from scipy import stats as st
    print("\n=== 시즌 단위 대응검정 (경보헤드 − 기준선) ===")
    o = M[M.family == pick].set_index("fold"); b = M[M.family == BASE].set_index("fold")
    idx = o.index.intersection(b.index)
    for m in cols:
        dd = (o.loc[idx, m] - b.loc[idx, m]).dropna()
        if len(dd) < 2 or dd.std(ddof=1) == 0:
            continue
        t, p = st.ttest_1samp(dd, 0.0)
        print(f"  {m:10s} delta={dd.mean():+.4f}  p={p:.4f}  ({len(idx)}시즌)")
    M.to_csv(RES / f"alarmhead_{proto}_season.csv", index=False)
    print(f"\n저장 → alarmhead_{proto}_season.csv")
    return M


if __name__ == "__main__":
    main()
