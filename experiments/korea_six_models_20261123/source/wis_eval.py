"""WIS (weighted interval score, Bracher et al. 2021) — P1b 주 프로토콜, 제안 모델 대 비교군.

구간 (논문 본문과 같은 절차)
  "Split conformal intervals are formed from the absolute residuals of the calibration
   season within each age-by-horizon cell and applied unchanged to the test season."
  → 폴드 f, 연령 a, 호라이즌 h 셀마다 cal 시즌 |y − ŷ| 로 반폭 q_α 를 정하고
    테스트 시즌 [ŷ − q_α, ŷ + q_α] 를 만든다. 중앙값 = 점예측.
  반폭 규칙 두 가지를 모두 계산한다 (논문 수치 0.802/0.800 재현 여부 확인용).
    conf  : 유한표본 split-conformal 순위 k = ⌈(n+1)(1−α)⌉ (k>n 이면 최대 잔차로 자름)
    quant : np.quantile(|r|, 1−α) (선형 보간)
  WIS 주 결과는 conf 로 낸다.

수준
  중앙 구간 10,20,…,90,95,98% (α = 0.9,…,0.1, 0.05, 0.02) + 중앙값 = FluSight 23분위 집합.
  WIS = [ ½|y−m| + Σ_k (α_k/2)·IS_{α_k} ] / (K + ½),  K = 11.

집계
  점별 WIS (원 단위) 와 WIS_z (= WIS / 폴드×연령 학습 SD, eval_ext._fold_ctx()).
  공통 평가점 = rank_p1b 와 같은 제한 (네 시즌 모두 산출하는 모델들 공통).
  시즌 평균 → 네 시즌 평균. 제안 모델과 시즌 단위 쌍대 t 검정 + 부호 수.

사용
  python wis_eval.py ["peakaware_d3_amp / valsel@ens5"]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as RP
from train import RES

PROTO = "P1b_realtime"
DEFAULT_OURS = "peakaware_d3_amp / valsel@ens5"
COMPARATORS = ["ridge_anchor_tuned / baseline", "lightgbm_anchor_tuned / baseline",
               "colagnn / valsel@ens3", "lstm / valsel@ens5", "persistence / baseline"]
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98])
ALPHAS = 1.0 - LEVELS
COV_LEVELS = (0.5, 0.8, 0.95)
CELL = ["fold", "age_group", "horizon", "date"]


def tag_of(ours):
    return "" if ours == DEFAULT_OURS else "_" + ours.split(" / ")[0]


def load_common(proto=PROTO, models=None):
    """rank_p1b.full() 과 같은 공통집합. test 는 공통점으로 제한, cal 은 그대로."""
    out, pick, ctx = RP.build(proto)
    te = out[out.split == "test"]
    te = te[te.model_id.isin(RP._full_season_models(te))]
    keep = RP._common_keep(te, models[0] if models else RP.OURS)   # D27 공정 공통점
    mask = pd.MultiIndex.from_frame(out[CELL]).isin(keep)
    d = out[(out.split != "test") | mask].copy()
    if models is not None:
        miss = [m for m in models if m not in set(d.model_id)]
        if miss:
            raise SystemExit(f"모델 없음: {miss}")
        d = d[d.model_id.isin(models)]
    n_common = len(keep)
    return d, ctx, n_common


def halfwidths(res_abs, alphas=ALPHAS, rule="conf"):
    r = np.sort(np.asarray(res_abs, float))
    n = len(r)
    if rule == "quant":
        return np.quantile(r, 1 - alphas)
    k = np.ceil((n + 1) * (1 - alphas)).astype(int)
    k = np.clip(k, 1, n)
    return r[k - 1]


def point_scores(d, ctx, rule="conf"):
    """모델별 테스트 점마다 WIS·커버리지·폭."""
    rows = []
    cal = d[d.split == "cal"]
    te = d[d.split == "test"]
    calg = {k: g for k, g in cal.groupby(["model_id", "fold", "age_group", "horizon"])}
    for k, g in te.groupby(["model_id", "fold", "age_group", "horizon"]):
        c = calg.get(k)
        if c is None or len(c) < 5:
            continue
        q = halfwidths((c.y_true - c.y_pred).abs().values, rule=rule)       # (K,)
        y = g.y_true.values[:, None]; m = g.y_pred.values[:, None]
        lo, hi = m - q[None, :], m + q[None, :]
        al = ALPHAS[None, :]
        IS = (hi - lo) + (2 / al) * (lo - y) * (y < lo) + (2 / al) * (y - hi) * (y > hi)
        wis = (0.5 * np.abs(y[:, 0] - m[:, 0]) + (al / 2 * IS).sum(1)) / (len(ALPHAS) + 0.5)
        sd = ctx[(k[1], k[2])]["sd"]
        r = dict(model_id=k[0], fold=k[1], age_group=k[2], horizon=int(k[3]),
                 n_cal=len(c))
        o = pd.DataFrame(dict(date=g.date.values, y_true=g.y_true.values,
                              y_pred=g.y_pred.values, wis=wis, wis_z=wis / sd,
                              ae_z=np.abs(y[:, 0] - m[:, 0]) / sd))
        for lv in COV_LEVELS:
            j = int(np.argmin(np.abs(LEVELS - lv)))
            o[f"cov{int(lv*100)}"] = ((y[:, 0] >= lo[:, j]) & (y[:, 0] <= hi[:, j])).astype(float)
            o[f"wid{int(lv*100)}_z"] = 2 * q[j] / sd
        for kk, v in r.items():
            o[kk] = v
        rows.append(o)
    return pd.concat(rows, ignore_index=True)


def paired(season, ours, metric, lower_better=True):
    o = season[season.model_id == ours].set_index("fold")[metric]
    out = []
    for mid in season.model_id.unique():
        if mid == ours:
            continue
        x = season[season.model_id == mid].set_index("fold")[metric]
        f = o.index.intersection(x.index)
        diff = (o.loc[f] - x.loc[f])
        better = (diff < 0) if lower_better else (diff > 0)
        t, p = (stats.ttest_1samp(diff, 0.0) if len(diff) >= 2 and diff.std() > 0
                else (np.nan, np.nan))
        out.append(dict(model_id=mid, metric=metric, delta_ours_minus=float(diff.mean()),
                        p_paired_t=float(p), ours_better=f"{int(better.sum())}/{len(diff)}"))
    return pd.DataFrame(out)


def main(ours=DEFAULT_OURS, proto=PROTO):
    models = [ours] + COMPARATORS
    d, ctx, n_common = load_common(proto, models)
    P = point_scores(d, ctx, rule="conf")
    Pq = point_scores(d, ctx, rule="quant")
    # 모든 모델이 점수를 가진 점으로 한 번 더 맞춤 (cal 셀이 비어 빠지는 경우 대비)
    k = P.groupby(CELL).model_id.nunique()
    keep = k[k == len(models)].index
    P = P.set_index(CELL).loc[keep].reset_index()
    Pq = Pq.set_index(CELL).loc[Pq.set_index(CELL).index.isin(keep)].reset_index()
    mets = ["wis_z", "wis", "ae_z", "cov50", "cov80", "cov95", "wid80_z", "wid95_z"]
    S = P.groupby(["model_id", "fold"])[mets].mean().reset_index()
    Sq = Pq.groupby(["model_id", "fold"])[["cov50", "cov80", "cov95", "wis_z"]].mean().reset_index()
    T = S.groupby("model_id")[mets].mean()
    T = T.join(Sq.groupby("model_id")[["cov50", "cov80", "cov95", "wis_z"]].mean()
               .add_suffix("_quantrule"))
    # 참고: 점 풀링 커버리지 (논문 0.802 등은 풀링일 가능성)
    T = T.join(P.groupby("model_id")[["cov80", "cov95", "wid80_z", "wid95_z"]].mean()
               .add_suffix("_pooled"))
    T = T.join(Pq.groupby("model_id")[["cov80", "cov95"]].mean().add_suffix("_pooled_quantrule"))
    tests = pd.concat([paired(S, ours, "wis_z"), paired(S, ours, "wis"),
                       paired(S, ours, "ae_z")])
    W = tests.pivot(index="model_id", columns="metric",
                    values=["delta_ours_minus", "p_paired_t", "ours_better"])
    W.columns = [f"{b}_{a}" for a, b in W.columns]
    T = T.join(W).sort_values("wis_z")
    T.insert(0, "ours", T.index == ours)
    T["n_points_per_model"] = len(P) // len(models)
    T["n_common_all_models"] = n_common
    tg = tag_of(ours)
    T.to_csv(RES / f"wis_P1b{tg}.csv")
    S.to_csv(RES / f"wis_P1b{tg}_season.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"ours = {ours}")
    print(f"평가점 {len(P)//len(models)}개/모델 (전 모델 공통집합 {n_common}), 시즌 {S.fold.nunique()}개\n")
    cols = ["wis_z", "wis", "ae_z", "cov50", "cov80", "cov95", "wid80_z", "wid95_z",
            "wis_z_delta_ours_minus", "wis_z_p_paired_t", "wis_z_ours_better",
            "wis_delta_ours_minus", "wis_p_paired_t", "wis_ours_better"]
    print("=== 시즌 평균 (conformal 순위 규칙) ===")
    print(T[cols].round(4).to_string())
    print("\n=== 참고: 반폭 규칙·풀링 방식별 커버리지 (논문 80%: PP 0.802 / ridge 0.800 / LGBM 0.784 / Cola 0.706) ===")
    print(T[["cov80", "cov95", "cov80_pooled", "cov95_pooled", "cov80_quantrule",
             "cov95_quantrule", "cov80_pooled_quantrule", "cov95_pooled_quantrule",
             "wid80_z_pooled", "wid95_z_pooled", "wis_z_quantrule"]].round(4).to_string())
    print("\n=== 시즌별 WIS_z ===")
    print(S.pivot(index="model_id", columns="fold", values="wis_z").round(4).to_string())
    return T, S


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OURS)
