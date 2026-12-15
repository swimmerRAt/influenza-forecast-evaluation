"""확장 평가 (리뷰 §1·§3) — 판별력·보정·피크 타이밍·경보 효용을 **한 표에서** 비교.

원고의 기존 평가는 (a) 고정 임계 경보 지표와 (b) 전체/피크 MAE 뿐이었다.
그 조합은 "예측을 통째로 올리면 개선되는" 지표만 보고 있었으므로, 다음을 추가한다.

  판별력   ROC-AUC, PR-AUC                       임계 무관 → **전역** 상향 이동으로 개선 불가
           **auc_cell, prauc_cell**              셀(시즌×연령×호라이즌) 내부 AUC의 평균.
                                                 사후 보정은 셀 단위로 적합되므로 셀 안에서는
                                                 단조 변환이고, 이 값은 원본과 같아야 한다.
                                                 → 사후 보정으로 복제 **불가능한** 판별력의 기준
  보정     Brier, ECE, calibration slope/intercept  잔차 기반 초과확률로 산출
  작동점   **matched-FAR recall** (주 지표)      보정 시즌에서 FAR=0.15가 되도록 임계를 맞춘 뒤
                                                 테스트에서 재현율 비교 → 임계 조정과 공정 비교
  피크     peak intensity error(부호), peak timing error(주)
  경보     선행시간(운영 정의 + 우측 절단 명시), 비용가중 효용
  정확도   전체 MAE, 고ILI MAE·편향

작동점 정합(matched-FAR)이 이 파일의 핵심이다.
  기존: 모든 모델이 동일 고정 임계(학습 q75)를 쓰므로, 예측을 올린 모델이 자동으로
        재현율↑·FAR↑ 가 되어 "개선"으로 보인다.
  수정: 각 모델의 임계를 **보정 시즌에서 FAR이 같아지도록** 맞춘 뒤 재현율을 비교한다.
        여기서도 앞선다면 그것은 작동점 이동이 아니라 순위(판별력) 개선이다.

선행시간 정의 (리뷰 §3의 요구사항)
  - 지속 조건: `PERSIST`주 연속 임계 초과여야 '유행 개시'로 인정 (단발 초과 제외)
  - 우측 절단: 예측이 시즌 내에 끝내 교차하지 않으면 **censored** 로 별도 집계 (제외하지 않음)
  - 운영 정의: lead_op = (실제 개시주 − 예측 개시주) + h  — 원점 기준 실제 경보 가능 시점
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
from evaluate import _fold_ctx as _ctx_raw


def _fold_ctx(nested=True):
    """개정판 실험은 nested 4분할이 기본 — 임계도 그 학습 구간에서 산출한다."""
    return _ctx_raw(nested=nested)
from train import RES

PERSIST = 2          # 유행 개시 인정에 필요한 연속 초과 주 수
TARGET_FAR = 0.15    # 작동점 정합 기준 (사전 등록)
COST_RATIOS = (1, 3, 5, 10)   # C_FN / C_FP
NBIN = 10


# ------------------------------------------------------------------ 보조
def _onset(mask: np.ndarray, persist: int = PERSIST):
    """persist주 연속 True가 시작되는 첫 인덱스. 없으면 None."""
    if len(mask) < persist:
        return None
    run = np.convolve(mask.astype(int), np.ones(persist, int), "valid")
    idx = np.flatnonzero(run == persist)
    return int(idx[0]) if len(idx) else None


def _far_at(thr_mult, g, ctx):
    """임계 배수 thr_mult에서의 FAR (음성 구간 중 경보 비율)."""
    thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(g["fold"], g["age_group"])])
    lab = g.y_true.values >= thr
    alarm = g.y_pred.values >= thr * thr_mult
    neg = ~lab
    return float((alarm & neg).sum() / max(neg.sum(), 1))


def _fit_thr_mult(cal, ctx, target=TARGET_FAR):
    """보정 시즌에서 FAR≈target이 되는 임계 배수를 탐색 (단조 → 이분 탐색)."""
    if len(cal) < 20:
        return 1.0
    lo, hi = 0.2, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _far_at(mid, cal, ctx) > target:
            lo = mid           # 임계를 올려야 FAR이 내려간다
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _resid_pool(cal, ctx):
    """보정 시즌 잔차를 연령 표준편차로 표준화해 **호라이즌별로** 모은다.
    h=1과 h=4는 오차 규모가 크게 다르므로 함께 섞으면 초과확률이 왜곡된다."""
    sd = np.array([ctx[(f, a)]["sd"] for f, a in zip(cal["fold"], cal["age_group"])])
    r = (cal.y_true.values - cal.y_pred.values) / sd
    return {int(h): r[cal.horizon.values == h] for h in sorted(cal.horizon.unique())}


def _p_exceed(te, ctx, pool):
    """점예측 + 보정 잔차 경험분포 → P(y ≥ 경보임계). 모든 조건에 동일 절차 적용."""
    if not isinstance(pool, dict) or not pool:
        return np.full(len(te), np.nan)
    sd = np.array([ctx[(f, a)]["sd"] for f, a in zip(te["fold"], te["age_group"])])
    thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(te["fold"], te["age_group"])])
    need = (thr - te.y_pred.values) / sd            # 잔차가 이 값 이상이면 초과
    out = np.full(len(te), np.nan)
    hh = te.horizon.values
    for h, r in pool.items():
        m = hh == h
        if m.sum() == 0 or len(r) < 15:
            continue
        out[m] = (r[None, :] >= need[m][:, None]).mean(1)
    return out


def _calib(p, lab):
    """Brier / ECE / calibration intercept·slope (로지스틱 재적합)."""
    ok = np.isfinite(p)
    p, lab = p[ok], lab[ok].astype(float)
    if len(p) < 20 or lab.std() == 0:
        return dict(brier=np.nan, ece=np.nan, cal_intercept=np.nan, cal_slope=np.nan)
    brier = float(np.mean((p - lab) ** 2))
    bins = np.clip((p * NBIN).astype(int), 0, NBIN - 1)
    ece = 0.0
    for b in range(NBIN):
        m = bins == b
        if m.sum():
            ece += m.sum() / len(p) * abs(p[m].mean() - lab[m].mean())
    eps = 1e-6
    lg = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    try:
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=500)
        m.fit(lg[:, None], lab)
        icpt, slope = float(m.intercept_[0]), float(m.coef_[0, 0])
    except Exception:
        icpt, slope = np.nan, np.nan
    return dict(brier=brier, ece=float(ece), cal_intercept=icpt, cal_slope=slope)


def reliability_curve(p, lab, nbin=NBIN):
    ok = np.isfinite(p)
    p, lab = p[ok], lab[ok].astype(float)
    bins = np.clip((p * nbin).astype(int), 0, nbin - 1)
    rows = []
    for b in range(nbin):
        m = bins == b
        if m.sum():
            rows.append(dict(bin=b, p_mean=float(p[m].mean()),
                             obs=float(lab[m].mean()), n=int(m.sum())))
    return pd.DataFrame(rows)


# --------------------------------------------------------- 셀 단위 (궤적) 지표
def cell_table(preds: pd.DataFrame, ctx=None) -> pd.DataFrame:
    """셀 = (condition, family, seed, fold, age, horizon) 궤적 지표.
    폴드=시즌이므로 이 표가 시즌·연령군·호라이즌별 **층화 보고**의 원자료가 된다."""
    ctx = ctx or _fold_ctx()
    te = preds[preds.split == "test"]
    rows = []
    for k, g in te.groupby(["condition", "family", "seed", "fold", "age_group", "horizon"]):
        cond, fam, seed, fold, age, h = k
        g = g.sort_values("target_idx")
        y, p = g.y_true.values, g.y_pred.values
        c = ctx[(fold, age)]
        hi_m = y >= c["high"]
        ay, ap = y >= c["alarm"], p >= c["alarm"]
        oy, op = _onset(ay), _onset(ap)
        r = dict(condition=cond, family=fam, seed=seed, fold=fold, age_group=age,
                 horizon=int(h), n=len(y),
                 mae=float(np.mean(np.abs(p - y))),
                 mae_z=float(np.mean(np.abs(p - y)) / c["sd"]),
                 high_mae=float(np.mean(np.abs(p - y)[hi_m])) if hi_m.any() else np.nan,
                 high_bias=float(np.mean((p - y)[hi_m])) if hi_m.any() else np.nan,
                 # 연령군마다 ILI 진폭이 5배 넘게 다르다. 절대 편향을 연령군·시즌에 걸쳐
                 # 평균내면 진폭이 큰 군(7-12, 13-18)이 표를 지배한다.
                 # 학습 구간 표준편차로 나눈 값이라야 층화 비교가 성립한다.
                 high_bias_z=float(np.mean((p - y)[hi_m]) / c["sd"]) if hi_m.any() else np.nan,
                 high_n=int(hi_m.sum()),
                 pie_signed=float((np.max(p) - np.max(y)) / max(np.max(y), 1e-8)),
                 pie=float(abs(np.max(p) - np.max(y)) / max(np.max(y), 1e-8)),
                 pte=float(abs(np.argmax(p) - np.argmax(y))),
                 pte_signed=float(np.argmax(p) - np.argmax(y)),
                 onset_true=oy, onset_pred=op,
                 onset_censored=int(oy is not None and op is None),
                 lead_traj=(float(oy - op) if (oy is not None and op is not None) else np.nan),
                 lead_op=(float(oy - op + h) if (oy is not None and op is not None) else np.nan))
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------- 시드/시즌 단위 집계 지표
def _agg_block(te, cal, ctx, thr_mult, pool):
    """한 블록(시드 또는 시즌)의 판별력·보정·작동점 지표."""
    thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(te["fold"], te["age_group"])])
    lab = te.y_true.values >= thr
    out = dict(n=len(te), pos=int(lab.sum()),
               mae=float(np.mean(np.abs(te.y_pred.values - te.y_true.values))))
    if lab.std() > 0:
        out["auc"] = float(roc_auc_score(lab, te.y_pred.values))
        out["prauc"] = float(average_precision_score(lab, te.y_pred.values))
    else:
        out["auc"] = out["prauc"] = np.nan
    out["auc_cell"], out["prauc_cell"], out["n_cell_auc"] = _auc_within(te, ctx)
    # 고정 임계 (원고 기존 방식)
    ap = te.y_pred.values >= thr
    out.update(_ops(lab, ap, "fix"))
    # 작동점 정합 (보정 시즌에서 FAR=TARGET_FAR가 되도록 임계 배수 조정)
    ap2 = te.y_pred.values >= thr * thr_mult
    out.update(_ops(lab, ap2, "mfar"))
    out["thr_mult"] = thr_mult
    # 오라클 작동점 재현율 — 보정 전이 품질을 상수로 묶은 진단 지표 (주 종점 아님)
    out["rec_far15_oracle"] = _rec_at_far(lab, te.y_pred.values)
    # 보정 (초과확률)
    p = _p_exceed(te, ctx, pool)
    out.update(_calib(p, lab))
    # 비용가중 효용 (낮을수록 손실 ↓ → 부호를 뒤집어 utility로 보고)
    for r in COST_RATIOS:
        for tag, a in (("fix", ap), ("mfar", ap2)):
            fp = int((a & ~lab).sum()); fn = int((~a & lab).sum())
            out[f"util{r}_{tag}"] = -float(r * fn + fp) / max(len(lab), 1)
    return out


def _auc_within(te, ctx):
    """**셀 내부(fold×연령×호라이즌) AUC**의 평균.

    왜 필요한가 — 사후 보정(E1·E4)은 posthoc.py에서 이 셀 단위로 계수를 적합한다.
    따라서 셀 *내부*에서는 단조 변환이고, 셀 내 AUC는 원본(A_mse)과 **정의상 같아야 한다.**
    반면 셀을 합쳐서 계산한 AUC(`auc`)는 셀마다 다른 보정이 들어가므로 바뀔 수 있다.

    즉 `auc`는 '셀 간 눈금맞춤'까지 포함한 값이고, `auc_cell`은 '한 시즌·연령·호라이즌 안에서의
    순위 매김 능력'만 본 값이다. **사후 보정으로 복제 불가능한 판별력 개선**을 주장하려면
    후자에서 앞서야 한다 — 전자의 개선은 보정 계수 적합만으로도 얻어진다.
    """
    v, w = [], []
    for _, g in te.groupby(["fold", "age_group", "horizon"]):
        thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(g["fold"], g["age_group"])])
        lab = g.y_true.values >= thr
        if lab.std() == 0 or len(lab) < 8:
            continue
        v.append(roc_auc_score(lab, g.y_pred.values))
        w.append(average_precision_score(lab, g.y_pred.values))
    return (float(np.mean(v)) if v else np.nan,
            float(np.mean(w)) if w else np.nan,
            len(v))


def _rec_at_far(lab, score, target=TARGET_FAR):
    """테스트 ROC 곡선 위에서 FAR=target 인 지점의 재현율 (오라클 작동점).

    왜 필요한가 — `rec_mfar`은 임계를 **보정 시즌에서** 맞추므로, 보정→테스트 전이가
    어긋나면 조건마다 실제 FAR이 달라진다(실측 0.09~0.18). 그 상태의 재현율 비교에는
    '판별력 차이'와 '보정 전이 품질 차이'가 섞여 있다.

    이 값은 테스트에서 직접 FAR을 맞추므로 **운영에서 달성 불가능**하지만(오라클),
    보정 전이를 상수로 묶어 **순위 매김 능력만** 남긴다. 주 종점이 아니라 진단용이다.
    """
    lab = np.asarray(lab, bool)
    if lab.std() == 0:
        return np.nan
    neg = np.sort(score[~lab])[::-1]
    k = int(np.floor(target * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf      # 음성 중 target 비율만 경보되는 임계
    return float((score[lab] > thr).mean())


def _ops(lab, alarm, tag):
    tp = int((lab & alarm).sum()); fp = int((~lab & alarm).sum())
    fn = int((lab & ~alarm).sum()); tn = int((~lab & ~alarm).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if np.isfinite(prec) and np.isfinite(rec) and prec + rec > 0 else np.nan
    far = fp / (fp + tn) if fp + tn else np.nan
    return {f"rec_{tag}": rec, f"far_{tag}": far, f"prec_{tag}": prec, f"f1_{tag}": f1}


def seed_table(preds: pd.DataFrame, ctx=None, by_season=False) -> pd.DataFrame:
    """(condition, family, seed[, fold]) 단위 집계.
    by_season=True면 시즌(fold)까지 쪼갠다 → 시즌 수준 대응비교(리뷰 §6)의 원자료."""
    ctx = ctx or _fold_ctx()
    keys = ["condition", "family", "seed"]
    rows = []
    for k, g in preds.groupby(keys):
        cal = g[g.split == "cal"]; te = g[g.split == "test"]
        if len(te) == 0:
            continue
        thr_mult = _fit_thr_mult(cal, ctx)       # 보정 시즌에서만 추정
        pool = _resid_pool(cal, ctx)
        blocks = ([(f, te[te.fold == f]) for f in sorted(te.fold.unique())]
                  if by_season else [(None, te)])
        for fold, sub in blocks:
            if len(sub) == 0:
                continue
            r = dict(zip(keys, k))
            if fold is not None:
                r["fold"] = fold
            r.update(_agg_block(sub, cal, ctx, thr_mult, pool))
            rows.append(r)
    return pd.DataFrame(rows)


def lead_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """선행시간 — 절단 건수를 함께 보고 (절단을 버리면 과대평가된다)."""
    g = cells.groupby(["condition", "family", "seed"])
    return g.agg(lead_traj=("lead_traj", "mean"), lead_op=("lead_op", "mean"),
                 censored=("onset_censored", "sum"),
                 n_traj=("onset_censored", "size")).reset_index()


def main(proto="P1_realtime", extra=("posthoc",)):
    ctx = _fold_ctx()
    files = sorted(RES.glob(f"preds_losszoo_{proto}*.csv"))
    if "posthoc" in extra and (RES / f"preds_posthoc_{proto}.csv").exists():
        files.append(RES / f"preds_posthoc_{proto}.csv")
    d = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)
    print(f"입력 {len(d)} rows / 조건 {d.condition.nunique()}개 / 계열 {d.family.nunique()}개")

    cells = cell_table(d, ctx)
    cells.to_csv(RES / f"ext_cells_{proto}.csv", index=False)
    S = seed_table(d, ctx, by_season=False)
    S.to_csv(RES / f"ext_seed_{proto}.csv", index=False)
    SS = seed_table(d, ctx, by_season=True)
    SS.to_csv(RES / f"ext_season_{proto}.csv", index=False)
    L = lead_summary(cells)
    L.to_csv(RES / f"ext_lead_{proto}.csv", index=False)

    # 조건별 요약 (계열·시드 평균)
    m = (S.groupby("condition")[["auc", "auc_cell", "prauc", "prauc_cell",
                                 "brier", "ece", "cal_slope",
                                 "rec_fix", "far_fix", "rec_mfar", "far_mfar",
                                 "rec_far15_oracle", "mae", "util5_mfar"]].mean())
    c = cells.groupby("condition")[["high_bias", "high_mae", "pie_signed", "pte"]].mean()
    tab = m.join(c).join(L.groupby("condition")[["lead_op", "censored"]].mean())
    tab = tab.sort_values("rec_mfar", ascending=False)
    tab.to_csv(RES / f"ext_summary_{proto}.csv")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(f"\n=== {proto} 조건별 요약 (계열 4 × 시드 3 평균) ===")
    print(tab.round(4).to_string())
    return tab


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1_realtime")
