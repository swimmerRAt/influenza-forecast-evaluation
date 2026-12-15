"""제안 모델(Peak-Aware PatchTST) 대 베이스라인 성능 비교 — 사전등록 D7 (docs/preregistration.md).

입력
  preds_losszoo_{proto}*.csv   DL 모델 (손실 조건별)
  preds_baselines_{proto}.csv  통계·ML 베이스라인 (baselines_rt.py)

비교 단위
  모델 = "family / condition". 제안 모델은 peakaware / proposed_L0.1.
  지표는 eval_ext와 **같은 함수**로 계산한다(경보 임계는 cal에서만 추정).
  분석 단위는 테스트 시즌(n=4) — 시드는 시즌 안에서 평균한다.

출력
  results/model_compare_{proto}_season.csv   모델 × 시즌 지표
  results/model_compare_{proto}_rank.csv     모델별 시즌 평균 (주 종점 순)
  results/model_compare_{proto}_tests.csv    제안 모델 − 비교 모델 검정 (Holm 포함)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from stats_infer import holm
from train import RES

OURS = "peakaware / proposed_L0.1"
PRIMARY = "mae_z"
SECONDARY = ["rec_mfar", "auc_cell", "abs_high_bias_z", "pte"]
LOWER_BETTER = {"mae_z": True, "rec_mfar": False, "auc_cell": False,
                "abs_high_bias_z": True, "pte": True, "mae": True}
TOST_MARGIN = 0.05
N_BOOT = 10000
RNG = np.random.default_rng(0)

# 비교 대상 (사전등록 D7)
DL_FAMILIES = ["dlinear", "nlinear", "lstm", "gru", "patchtst_vanilla"]
EXTRA = [("peakaware", "A_mse")]          # 구조 기여 대조


def load(proto):
    parts = []
    for f in sorted(RES.glob(f"preds_losszoo_{proto}*.csv")):
        d = pd.read_csv(f, parse_dates=["date"])
        keep = (((d.family == "peakaware") & d.condition.isin(["proposed_L0.1", "A_mse"]))
                | (d.family.isin(DL_FAMILIES) & (d.condition == "A_mse")))
        parts.append(d[keep & d.split.isin(["cal", "test"])])
    b = RES / f"preds_baselines_{proto}.csv"
    if b.exists():
        parts.append(pd.read_csv(b, parse_dates=["date"]))
    d = pd.concat(parts, ignore_index=True)
    d["model_id"] = d.family + " / " + d.condition
    return d


def season_metrics(d, ctx):
    """모델 × 시드 × 시즌 지표 → 시드 평균 → 모델 × 시즌."""
    S = E.seed_table(d, ctx, by_season=True)                  # condition·family·seed·fold
    C = E.cell_table(d, ctx)
    C["abs_high_bias_z"] = C.high_bias_z.abs()
    ca = (C.groupby(["condition", "family", "seed", "fold"])
          [["mae_z", "high_bias_z", "abs_high_bias_z", "pte", "lead_op"]].mean().reset_index())
    M = S.merge(ca, on=["condition", "family", "seed", "fold"], how="left")
    M["model_id"] = M.family + " / " + M.condition
    cols = ["mae", "mae_z", "rec_mfar", "far_mfar", "auc_cell", "auc", "high_bias_z",
            "abs_high_bias_z", "pte", "lead_op"]
    return M.groupby(["model_id", "fold"])[cols].mean().reset_index()


def compare(M, ours=OURS):
    rows = []
    mets = [PRIMARY] + SECONDARY
    o = M[M.model_id == ours].set_index("fold")
    for other in sorted(set(M.model_id) - {ours}):
        x = M[M.model_id == other].set_index("fold")
        folds = o.index.intersection(x.index)
        for met in mets:
            diff = (o.loc[folds, met] - x.loc[folds, met]).dropna()
            n = len(diff)
            r = dict(comparator=other, metric=met, n_season=n,
                     ours=float(o.loc[folds, met].mean()), other=float(x.loc[folds, met].mean()),
                     delta=float(diff.mean()) if n else np.nan)
            better = (diff < 0) if LOWER_BETTER[met] else (diff > 0)
            r["seasons_ours_better"] = f"{int(better.sum())}/{n}"
            if n >= 2 and diff.std(ddof=1) > 0:
                t, p = stats.ttest_1samp(diff, 0.0)
                se = stats.sem(diff); hw = se * stats.t.ppf(0.975, n - 1)
                r.update(lo=float(diff.mean() - hw), hi=float(diff.mean() + hw), p=float(p))
                draws = np.array([RNG.choice(diff.values, n, replace=True).mean()
                                  for _ in range(N_BOOT)])
                r.update(boot_lo=float(np.percentile(draws, 2.5)),
                         boot_hi=float(np.percentile(draws, 97.5)))
                if met == PRIMARY:
                    p1 = stats.t.sf((diff.mean() + TOST_MARGIN) / se, n - 1)
                    p2 = stats.t.cdf((diff.mean() - TOST_MARGIN) / se, n - 1)
                    r["p_tost"] = float(max(p1, p2))
            rows.append(r)
    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for met, g in R.groupby("metric"):
        R.loc[g.index, "p_holm"] = holm(g["p"].fillna(1.0).values)
    return R


def cell_wins(d, ctx, ours=OURS):
    """기술 통계: 시즌×연령 셀에서 제안 모델의 mae_z가 비교 모델보다 낮은 비율 (검정 아님)."""
    C = E.cell_table(d, ctx)
    C["model_id"] = C.family + " / " + C.condition
    g = C.groupby(["model_id", "fold", "age_group"]).mae_z.mean().unstack("model_id")
    if ours not in g:
        return pd.Series(dtype=float)
    return (g.drop(columns=[ours]).gt(g[ours], axis=0).mean()).rename("cell_win_rate")


def main(proto="P1_realtime", scope="all"):
    """scope="dl": 딥러닝 모델끼리만 비교 (사전등록 이탈기록 D8).
    통계·ML 베이스라인을 빼면 Holm 보정 대상 수도 줄어든다 — 그 사실을 보고서에 함께 적는다."""
    ctx = E._fold_ctx()
    d = load(proto)
    if scope == "dl":
        d = d[d.condition != "baseline"]
    sfx = "" if scope == "all" else f"_{scope}"
    have = sorted(d.model_id.unique())
    print(f"입력 모델 {len(have)}개")
    if OURS not in have:
        raise SystemExit(f"제안 모델 예측({OURS})이 아직 없다 — peakaware_zoo.py 완료 후 실행")
    M = season_metrics(d, ctx)
    M.to_csv(RES / f"model_compare_{proto}{sfx}_season.csv", index=False)
    rank = (M.groupby("model_id").mean(numeric_only=True).sort_values(PRIMARY))
    rank = rank.join(cell_wins(d, ctx))
    rank.to_csv(RES / f"model_compare_{proto}{sfx}_rank.csv")
    R = compare(M)
    R.to_csv(RES / f"model_compare_{proto}{sfx}_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n=== 모델별 시즌 평균 (주 종점 mae_z 오름차순) ===")
    print(rank[["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pte",
                "cell_win_rate"]].round(4).to_string())
    print(f"\n=== 주 종점 {PRIMARY}: 제안 모델 − 비교 모델 (음수 = 제안 모델이 더 정확) ===")
    print(R[R.metric == PRIMARY][["comparator", "delta", "lo", "hi", "p", "p_holm", "p_tost",
                                  "seasons_ours_better"]].sort_values("delta")
          .round(4).to_string(index=False))
    return M, R


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1_realtime",
         sys.argv[2] if len(sys.argv) > 2 else "all")
