"""임계 무관 판별력(ROC-AUC / PR-AUC) + FAR 등가성(TOST) + Holm 보정 재현 스크립트.

배경:
  경보 재현율·오경보율은 단일 임계(학습구간 q75)에 의존하므로, 예측을 통째로 상향하면
  ROC 곡선 위를 이동할 뿐 판별력이 개선되지 않아도 재현율이 오른다.
  따라서 손실의 효과를 **임계와 무관하게** 검증한다.

산출:
  results/auc_by_lambda.csv        계열 통합 λ별 AUC/PR-AUC + paired t (n=12)
  results/auc_by_family.csv        계열별 λ=0 vs 2.0
  results/lambda_grid_holm.csv     λ별 7지표 Δ·95% CI·Holm 보정 p (n=18)
  results/far_tost.csv             오경보율 등가성 검정
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
LAMS = [0.0, 0.1, 0.4, 1.0, 2.0]
FAMS = ["dlinear", "gru", "lstm", "nlinear"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import _fold_ctx          # 재현율·FAR과 **동일한** 경보 임계를 재사용


def _paired(a, b):
    """b - a 의 평균·95% CI·paired t p값."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    m, se = d.mean(), stats.sem(d)
    t, p = stats.ttest_rel(b, a)
    h = se * stats.t.ppf(0.975, n - 1)
    return m, m - h, m + h, p


def holm(pv):
    pv = np.asarray(pv, float)
    o = np.argsort(pv); n = len(pv)
    out = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (n - i) * pv[k])
        out[k] = min(run, 1.0)
    return out


def alarm_labels(d):
    """경보 라벨 = y_true ≥ (폴드 **학습구간** 연령별 q75).
    §2.2·§4.2의 재현율/오경보율과 정확히 같은 임계를 쓰므로 두 표가 직접 비교된다."""
    ctx = _fold_ctx()
    thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(d["fold"], d["age_group"])])
    return d["y_true"].values >= thr


def auc_tables(pred_csv=RES / "preds_lossgen_1.csv"):
    d = pd.read_csv(pred_csv)
    d["fam"] = d["model"].str.rsplit("_L", n=1).str[0]
    d["lam"] = d["model"].str.rsplit("_L", n=1).str[1].astype(float)
    d["alarm"] = alarm_labels(d)

    rows = []
    for (fam, lam, seed), g in d.groupby(["fam", "lam", "seed"]):
        if g["alarm"].nunique() < 2:
            continue
        rows.append(dict(fam=fam, lam=lam, seed=seed,
                         auc=roc_auc_score(g["alarm"], g["y_pred"]),
                         prauc=average_precision_score(g["alarm"], g["y_pred"])))
    S = pd.DataFrame(rows)
    S.to_csv(RES / "auc_seed_level.csv", index=False)

    # ---- 계열 통합: 시드 단위 paired (n = 계열수 × 시드수) ----
    key = ["fam", "seed"]
    base = S[S.lam == 0.0].set_index(key)
    out = []
    for lam in LAMS:
        cur = S[S.lam == lam].set_index(key)
        idx = base.index.intersection(cur.index)
        r = dict(lam=lam, n=len(idx),
                 auc=cur.loc[idx, "auc"].mean(), prauc=cur.loc[idx, "prauc"].mean())
        if lam > 0:
            for m in ("auc", "prauc"):
                dd, lo, hi, p = _paired(base.loc[idx, m], cur.loc[idx, m])
                r |= {f"d_{m}": dd, f"lo_{m}": lo, f"hi_{m}": hi, f"p_{m}": p}
        out.append(r)
    A = pd.DataFrame(out); A.to_csv(RES / "auc_by_lambda.csv", index=False)

    # ---- 계열별 λ=0 → 2.0 (일관성 점검: GRU 반례) ----
    fb = []
    for fam in FAMS:
        b = S[(S.fam == fam) & (S.lam == 0.0)].set_index("seed")
        c = S[(S.fam == fam) & (S.lam == 2.0)].set_index("seed")
        i = b.index.intersection(c.index)
        dd, lo, hi, p = _paired(b.loc[i, "auc"], c.loc[i, "auc"])
        fb.append(dict(fam=fam, auc_l0=b.loc[i, "auc"].mean(), auc_l2=c.loc[i, "auc"].mean(),
                       delta=dd, lo=lo, hi=hi, p=p))
    F = pd.DataFrame(fb); F.to_csv(RES / "auc_by_family.csv", index=False)
    return A, F


METRICS = ["rec", "far", "lead", "bias", "f1", "pw", "mae"]


def lambda_grid(metrics_csv=RES / "loss_generality_metrics.csv"):
    """λ별 7지표에 대해 Δ·95% CI·Holm 보정 p. bias는 절댓값으로 비교."""
    m = pd.read_csv(metrics_csv).copy()
    m["bias"] = m["bias"].abs()
    key = ["fam", "seed"]
    base = m[m.lam == 0.0].set_index(key)
    rows = []
    for lam in [l for l in LAMS if l > 0]:
        cur = m[m.lam == lam].set_index(key)
        idx = base.index.intersection(cur.index)
        blk = []
        for met in METRICS:
            dd, lo, hi, p = _paired(base.loc[idx, met], cur.loc[idx, met])
            blk.append(dict(lam=lam, metric=met, n=len(idx),
                            base=base.loc[idx, met].mean(), val=cur.loc[idx, met].mean(),
                            delta=dd, lo=lo, hi=hi, p=p))
        b = pd.DataFrame(blk)
        b["p_holm"] = holm(b["p"].values)      # λ 블록 내 7지표 보정
        rows.append(b)
    G = pd.concat(rows, ignore_index=True)
    G.to_csv(RES / "lambda_grid_holm.csv", index=False)
    return G


def far_tost(metrics_csv=RES / "loss_generality_metrics.csv", lam=2.0, margins=(0.10, 0.20)):
    """오경보율 등가성 검정 — '변화 없음'을 주장하려면 p<0.05 여야 한다."""
    m = pd.read_csv(metrics_csv)
    key = ["fam", "seed"]
    b = m[m.lam == 0.0].set_index(key); c = m[m.lam == lam].set_index(key)
    i = b.index.intersection(c.index)
    x, y = b.loc[i, "far"].values, c.loc[i, "far"].values
    d = y - x; n = len(d); se = stats.sem(d); df = n - 1
    dd, lo, hi, p = _paired(x, y)
    rows = []
    for mg in margins:
        delta = mg * x.mean()                              # 상대 마진 → 절대 마진
        p_lo = stats.t.sf((d.mean() + delta) / se, df)     # H0: Δ ≤ −delta
        p_hi = stats.t.cdf((d.mean() - delta) / se, df)    # H0: Δ ≥ +delta
        rows.append(dict(lam=lam, margin_rel=mg, margin_abs=delta,
                         delta=dd, lo=lo, hi=hi, p_ttest=p,
                         p_tost=max(p_lo, p_hi),
                         equivalent=max(p_lo, p_hi) < 0.05))
    # 현재 효과크기를 80% 검정력으로 탐지하는 데 필요한 표본 수
    eff = abs(d.mean()) / d.std(ddof=1)
    need = int(np.ceil((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) ** 2 / eff ** 2)) if eff > 0 else np.nan
    T = pd.DataFrame(rows); T["n"] = n; T["n_needed_80pct"] = need
    T["rel_lo"] = T["lo"] / x.mean(); T["rel_hi"] = T["hi"] / x.mean()
    T.to_csv(RES / "far_tost.csv", index=False)
    return T


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_columns", 50)
    A, F = auc_tables()
    print("=== ROC/PR-AUC (계열 통합, 시드 단위 paired) ===\n", A.round(4), "\n")
    print("=== 계열별 λ=0 → 2.0 ===\n", F.round(4), "\n")
    G = lambda_grid()
    for lam, g in G.groupby("lam"):
        print(f"=== λ={lam} (Holm 보정, n={g['n'].iloc[0]}) ===")
        print(g[["metric", "base", "val", "delta", "lo", "hi", "p", "p_holm"]].round(4).to_string(index=False), "\n")
    print("=== 오경보율 TOST ===\n", far_tost().round(4))
