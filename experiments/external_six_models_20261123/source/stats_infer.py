"""통계적 추론 재설계 (리뷰 §6) — 시드는 독립 표본이 아니다.

문제
  기존 원고는 (계열 6 × 시드 3 = 18)을 독립 표본으로 보고 paired t-test를 했다.
  ① 시드는 데이터 독립 반복이 아니라 같은 데이터에 대한 학습 난수다.
  ② 계열 간 편향 상관이 0.78~0.93으로 매우 높다 → 유효 표본은 3~4에 가깝다.
  ③ 시즌(폴드) 내 인접 주의 오차는 강하게 자기상관한다.

이 파일이 제공하는 네 가지 추론 (모두 같은 Δ에 대해 보고 → 결론의 강건성 노출)
  1) season_paired    시즌 단위 대응비교. 각 test 시즌에서 조건 간 차이를 계산 후 n=시즌수로 검정
  2) block_bootstrap  시즌 블록 부트스트랩 (시즌을 통째로 복원추출) — 정규성·독립성 가정 없음
  3) mixed_effects    계열·시즌을 랜덤효과로 둔 혼합모형 (유효 표본 축소를 모형이 흡수)
  4) cluster_robust   계열 클러스터 로버스트 표준오차 OLS

사전 등록된 종점 (docs/preregistration.md)
  주 종점   : rec_mfar  (보정 시즌에서 FAR=0.15로 맞춘 임계에서의 피크 재현율)
  보조 종점 : auc, prauc, brier, high_bias, pte, mae, lead_op
  다중성    : 보조 종점 전체에 Holm 보정. 그 외는 탐색적으로 명시.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from train import RES

PRIMARY = "rec_mfar"
SECONDARY = ["auc", "prauc", "brier", "high_bias", "pte", "mae", "lead_op"]
# 사전 등록 이후에 추가된 지표 — **탐색적**으로만 보고한다(Holm 보정 대상 아님).
# auc_cell: 셀(시즌×연령×호라이즌) 내부 AUC. 사후 보정은 셀 단위로 적합되므로 이 값을
#   정의상 바꾸지 못한다 → "사후 보정으로 복제 불가능한 판별력"의 유일한 척도.
#   사전 등록 목록에 없으므로 "유의하다"는 표현을 쓰지 않는다.
EXPLORATORY = ["auc_cell", "prauc_cell"]
REF = "A_mse"
N_BOOT = 10000
RNG = np.random.default_rng(0)


def holm(pv):
    pv = np.asarray(pv, float)
    o = np.argsort(pv); n = len(pv); out = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (n - i) * pv[k]); out[k] = min(run, 1.0)
    return out


# ---------------------------------------------------------------- 1) 시즌 단위
def season_paired(df, metric, cond, ref=REF):
    """각 시즌에서 (조건 − 기준)의 계열·시드 평균을 구한 뒤, 시즌을 표본으로 대응검정."""
    a = df[df.condition == ref].set_index(["family", "seed", "fold"])[metric]
    b = df[df.condition == cond].set_index(["family", "seed", "fold"])[metric]
    i = a.index.intersection(b.index)
    d = (b.loc[i] - a.loc[i]).groupby(level="fold").mean().dropna()
    n = len(d)
    if n < 2:
        return dict(delta=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n_season=n)
    t, p = stats.ttest_1samp(d, 0.0)
    h = stats.sem(d) * stats.t.ppf(0.975, n - 1)
    return dict(delta=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h),
                p=float(p), n_season=n)


# ------------------------------------------------------- 2) 시즌 블록 부트스트랩
def block_bootstrap(df, metric, cond, ref=REF, n_boot=N_BOOT):
    """시즌을 블록으로 복원추출 → Δ의 분포. 시즌 내 자기상관·계열 상관을 블록이 흡수."""
    a = df[df.condition == ref].set_index(["family", "seed", "fold"])[metric]
    b = df[df.condition == cond].set_index(["family", "seed", "fold"])[metric]
    i = a.index.intersection(b.index)
    d = (b.loc[i] - a.loc[i]).reset_index().rename(columns={0: "d"})
    d.columns = ["family", "seed", "fold", "d"]
    d = d.dropna()
    seasons = sorted(d.fold.unique())
    by = {s: d[d.fold == s]["d"].values for s in seasons}
    if len(seasons) < 2:
        return dict(boot_delta=np.nan, boot_lo=np.nan, boot_hi=np.nan, boot_p=np.nan)
    obs = float(np.mean([by[s].mean() for s in seasons]))
    draws = np.empty(n_boot)
    for k in range(n_boot):
        pick = RNG.choice(seasons, size=len(seasons), replace=True)
        draws[k] = np.mean([by[s].mean() for s in pick])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # 부호 기반 양측 p (0을 포함하지 않는 최소 신뢰수준)
    pr = float(np.mean(draws <= 0)) if obs > 0 else float(np.mean(draws >= 0))
    return dict(boot_delta=obs, boot_lo=float(lo), boot_hi=float(hi),
                boot_p=float(min(1.0, 2 * max(pr, 1.0 / n_boot))))


# ------------------------------------------------------------- 3) 혼합효과 모형
def mixed_effects(df, metric, cond, ref=REF):
    """Δ_{계열,시드,시즌} ~ 1 + (1|계열) + (1|시즌).
    절편의 유의성이 '계열·시즌 변동을 감안한' 평균 효과다."""
    import statsmodels.formula.api as smf
    a = df[df.condition == ref].set_index(["family", "seed", "fold"])[metric]
    b = df[df.condition == cond].set_index(["family", "seed", "fold"])[metric]
    i = a.index.intersection(b.index)
    d = (b.loc[i] - a.loc[i]).reset_index()
    d.columns = ["family", "seed", "fold", "d"]
    d = d.dropna()
    if d.d.nunique() < 3 or d.family.nunique() < 2:
        return dict(me_delta=np.nan, me_se=np.nan, me_p=np.nan)
    try:
        m = smf.mixedlm("d ~ 1", d, groups=d["family"], re_formula="1",
                        vc_formula={"fold": "0 + C(fold)"}).fit(reml=True)
        return dict(me_delta=float(m.params["Intercept"]),
                    me_se=float(m.bse["Intercept"]), me_p=float(m.pvalues["Intercept"]))
    except Exception as e:
        return dict(me_delta=np.nan, me_se=np.nan, me_p=np.nan, me_err=str(e)[:60])


# ------------------------------------------------------ 4) 클러스터 로버스트 OLS
def cluster_robust(df, metric, cond, ref=REF, cluster="family"):
    import statsmodels.formula.api as smf
    sub = df[df.condition.isin([ref, cond])].copy()
    sub["is_cond"] = (sub.condition == cond).astype(int)
    sub = sub.dropna(subset=[metric])
    if sub.is_cond.nunique() < 2:
        return dict(cr_delta=np.nan, cr_se=np.nan, cr_p=np.nan)
    m = smf.ols(f"{metric} ~ is_cond", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub[cluster]})
    return dict(cr_delta=float(m.params["is_cond"]), cr_se=float(m.bse["is_cond"]),
                cr_p=float(m.pvalues["is_cond"]))


# ------------------------------------------------- 5) 등가성 검정 (TOST)
# "유의하지 않다"를 "차이가 없다"로 읽으면 안 된다. 그 둘을 가르는 것이 등가성 검정이다.
# 주 종점(재현율)의 등가 여백은 0.05 — 경보 재현율 5%p 차이는 운영상 무시할 수 있다고 본다.
# 이 여백은 결과를 본 뒤 정했으므로 **탐색적**이다(preregistration.md 이탈기록 D5).
TOST_MARGIN = {"rec_mfar": 0.05}


def tost(df, metric, cond, ref=REF, margin=None):
    """시즌 단위 Δ에 대한 두 단측검정. p_tost < .05 면 '여백 안에서 동등'."""
    margin = margin if margin is not None else TOST_MARGIN.get(metric)
    if margin is None:
        return dict(tost_margin=np.nan, p_tost=np.nan, tost_equiv=np.nan)
    a = df[df.condition == ref].set_index(["family", "seed", "fold"])[metric]
    b = df[df.condition == cond].set_index(["family", "seed", "fold"])[metric]
    i = a.index.intersection(b.index)
    d = (b.loc[i] - a.loc[i]).groupby(level="fold").mean().dropna()
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        return dict(tost_margin=margin, p_tost=np.nan, tost_equiv=np.nan)
    se = stats.sem(d)
    p_lo = stats.t.sf((d.mean() + margin) / se, n - 1)     # H0: Δ ≤ −margin
    p_hi = stats.t.cdf((d.mean() - margin) / se, n - 1)    # H0: Δ ≥ +margin
    p = float(max(p_lo, p_hi))
    return dict(tost_margin=float(margin), p_tost=p, tost_equiv=int(p < 0.05))


# ------------------------------------------------------------------ 실행
def compare(df, conds, metrics=None, ref=REF):
    metrics = metrics or ([PRIMARY] + SECONDARY + EXPLORATORY)
    rows = []
    for cond in conds:
        for met in metrics:
            if met not in df.columns:
                continue
            r = dict(condition=cond, metric=met, ref=ref)
            r.update(season_paired(df, met, cond, ref))
            r.update(block_bootstrap(df, met, cond, ref))
            r.update(mixed_effects(df, met, cond, ref))
            r.update(cluster_robust(df, met, cond, ref))
            r.update(tost(df, met, cond, ref))
            rows.append(r)
    R = pd.DataFrame(rows)
    R["tier"] = np.where(R.metric == PRIMARY, "primary",
                         np.where(R.metric.isin(SECONDARY), "secondary", "exploratory"))
    # 다중성: 보조 종점에 대해 조건별 Holm (주 종점은 단일 사전 종점이므로 보정 대상 아님)
    R["p_holm"] = np.nan
    for cond, g in R.groupby("condition"):
        sec = g[g.metric.isin(SECONDARY)]
        if len(sec):
            R.loc[sec.index, "p_holm"] = holm(sec["p"].fillna(1.0).values)
    return R


def main(proto="P1_realtime"):
    S = pd.read_csv(RES / f"ext_season_{proto}.csv")
    cells = pd.read_csv(RES / f"ext_cells_{proto}.csv")
    # 궤적 지표(high_bias·pte·lead_op)는 셀 표에서 시즌 단위로 합친다
    cellagg = (cells.groupby(["condition", "family", "seed", "fold"])
               [["high_bias", "pte", "lead_op", "pie_signed"]].mean().reset_index())
    D = S.merge(cellagg, on=["condition", "family", "seed", "fold"], how="left")
    conds = [c for c in D.condition.unique() if c != REF]
    R = compare(D, conds)
    R.to_csv(RES / f"stats_{proto}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"=== 주 종점 {PRIMARY} (기준 {REF}) — 네 가지 추론 ===")
    p = R[R.metric == PRIMARY][["condition", "delta", "lo", "hi", "p", "n_season",
                                "boot_lo", "boot_hi", "boot_p", "me_p", "cr_p",
                                "p_tost", "tost_equiv"]]
    print(p.round(4).to_string(index=False))
    print(f"  (p_tost: 여백 ±{TOST_MARGIN[PRIMARY]} 등가성 검정. "
          f"차이검정과 등가성검정이 **둘 다** 기각 실패면 결론 불가 = 검정력 부족)")
    print(f"\n=== 탐색적: auc_cell (사후 보정이 바꿀 수 없는 판별력) ===")
    x = R[R.metric.isin(EXPLORATORY)][["condition", "metric", "delta", "lo", "hi", "p", "boot_p"]]
    print(x.round(4).to_string(index=False))
    print(f"\n=== 보조 종점 (Holm 보정) ===")
    q = R[R.metric.isin(SECONDARY)][["condition", "metric", "delta", "lo", "hi",
                                     "p", "p_holm", "boot_p", "me_p"]]
    print(q.round(4).to_string(index=False))
    return R


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1_realtime")
