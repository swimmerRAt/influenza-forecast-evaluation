"""경보: 동일 *실현* FAR 에서의 재현율, PR/ROC 곡선 — P1b 주 프로토콜 (리뷰 0926 §2-6 대응).

정의 (eval_ext / model_compare 와 동일)
  사건    y_true ≥ ctx[(fold, age)]["alarm"]  (폴드 학습 구간 75백분위)
  경보    y_pred ≥ mult × 같은 임계.  모델마다 배수 하나 → 점수 s = y_pred / 임계
  운영점  mult 는 cal 시즌에서 FAR = 0.15 가 되도록 적합 (E._fit_thr_mult) = 논문 방식

산출 (모두 테스트 시즌, 공통 평가점 = rank_p1b 제한)
  [운영]  rec_mfar / far_mfar / prec_mfar      cal 적합 배수 그대로 (논문 표 수치 재현용)
  [오라클·기술]  rec@FAR f (f = .05 .10 .15 .20) 테스트 시즌 안에서 실현 FAR = f 가 되도록
                임계를 맞춘다. 시즌별로 계산 후 네 시즌 평균 (+ 네 시즌 풀링값).
                점수는 s = y_pred / 임계 (논문 경보 규칙과 같은 척도).
  [오라클·기술]  rec@ridgeFAR   각 시즌에서 ridge(튜닝·앵커)의 실현 FAR 과 같게 맞춘 재현율
                rec@oursFAR    각 시즌에서 제안 모델의 실현 FAR 과 같게 맞춘 재현율
  [임계 무관]   ROC-AUC, PR-AUC(AP)  — 풀링(s 척도, 그리고 eval_ext 와 같은 원척도 y_pred)
                                     — 셀 내부(fold×연령×호라이즌) 평균 = eval_ext._auc_within
  시즌 단위 쌍대 t 검정(제안 − 비교, n=4) + 부호 수.

곡선 파일: results/alarm_equalfar_P1b{tag}_curves.csv (시즌 풀링, s 척도의 ROC·PR 점)

사용
  python alarm_equalfar.py ["peakaware_d3_amp / valsel@ens5"]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
import wis_eval as W
from train import RES

FARS = (0.05, 0.10, 0.15, 0.20)
RIDGE = "ridge_anchor_tuned / baseline"


def _thr(g, ctx):
    return np.array([ctx[(f, a)]["alarm"] for f, a in zip(g.fold, g.age_group)])


def rec_at_far(lab, s, f):
    """테스트 안에서 실현 FAR ≤ f 인 가장 낮은 임계의 재현율 (eval_ext._rec_at_far 와 같은 규칙).
    동점 때문에 실현 FAR 이 f 보다 조금 낮을 수 있다 → 실현 FAR 도 함께 반환."""
    lab = np.asarray(lab, bool)
    if lab.all() or (~lab).all():
        return np.nan, np.nan
    neg = np.sort(s[~lab])[::-1]
    k = int(np.floor(f * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    return float((s[lab] > thr).mean()), float((s[~lab] > thr).mean())


def _ops(lab, al):
    tp = (al & lab).sum(); fp = (al & ~lab).sum()
    return (tp / max(lab.sum(), 1), fp / max((~lab).sum(), 1), tp / max(al.sum(), 1))


def block(g, ctx, mult, far_targets):
    thr = _thr(g, ctx)
    lab = g.y_true.values >= thr
    s = g.y_pred.values / thr
    r = dict(n=len(g), pos=int(lab.sum()), neg=int((~lab).sum()))
    rec, far, prec = _ops(lab, s >= mult)
    r.update(rec_mfar=rec, far_mfar=far, prec_mfar=prec, mult=mult)
    for f in FARS:
        r[f"rec@far{int(f*100):02d}"], r[f"realfar@far{int(f*100):02d}"] = rec_at_far(lab, s, f)
    for nm, f in far_targets.items():
        r[f"rec@{nm}FAR"], r[f"realfar@{nm}FAR"] = rec_at_far(lab, s, f)
        r[f"{nm}FAR_target"] = f
    ok = lab.std() > 0
    r["roc_auc"] = roc_auc_score(lab, s) if ok else np.nan
    r["pr_auc"] = average_precision_score(lab, s) if ok else np.nan
    r["roc_auc_raw"] = roc_auc_score(lab, g.y_pred.values) if ok else np.nan   # eval_ext 'auc'
    r["pr_auc_raw"] = average_precision_score(lab, g.y_pred.values) if ok else np.nan
    r["auc_cell"], r["prauc_cell"], r["n_cell"] = E._auc_within(g, ctx)
    return r


def main(ours=W.DEFAULT_OURS, proto=W.PROTO):
    models = [ours] + W.COMPARATORS
    d, ctx, n_common = W.load_common(proto, models)
    te_all = d[d.split == "test"]
    k = te_all.groupby(W.CELL).model_id.nunique()
    keep = k[k == len(models)].index
    mult = {m: E._fit_thr_mult(d[(d.model_id == m) & (d.split == "cal")], ctx) for m in models}

    # 1차: 시즌별 cal 적합 운영점의 실현 FAR (ridge·제안 모델)
    def realized(m, fold=None):
        g = te_all[te_all.model_id == m]
        if fold is not None:
            g = g[g.fold == fold]
        g = g.set_index(W.CELL).loc[g.set_index(W.CELL).index.isin(keep)].reset_index()
        thr = _thr(g, ctx); lab = g.y_true.values >= thr
        return _ops(lab, g.y_pred.values / thr >= mult[m])[1]

    rows, pooled = [], []
    folds = sorted(te_all.fold.unique())
    for m in models:
        g0 = te_all[te_all.model_id == m]
        g0 = g0.set_index(W.CELL).loc[g0.set_index(W.CELL).index.isin(keep)].reset_index()
        for f in folds:
            tg = {"ridge": realized(RIDGE, f), "ours": realized(ours, f)}
            r = dict(model_id=m, fold=f); r.update(block(g0[g0.fold == f], ctx, mult[m], tg))
            rows.append(r)
        tg = {"ridge": realized(RIDGE), "ours": realized(ours)}
        r = dict(model_id=m, fold="pooled"); r.update(block(g0, ctx, mult[m], tg))
        pooled.append(r)
    S = pd.DataFrame(rows); PL = pd.DataFrame(pooled).set_index("model_id")

    mets = (["rec_mfar", "far_mfar", "prec_mfar"]
            + [f"rec@far{int(f*100):02d}" for f in FARS] + ["rec@ridgeFAR", "rec@oursFAR"]
            + ["pr_auc", "roc_auc", "pr_auc_raw", "roc_auc_raw", "auc_cell", "prauc_cell"])
    lower = {"far_mfar": True}
    T = S.groupby("model_id")[mets + ["realfar@ridgeFAR", "ridgeFAR_target"]].mean()
    tests = []
    for met in mets:
        tests.append(W.paired(S, ours, met, lower_better=lower.get(met, False)))
    tests = pd.concat(tests)
    TW = tests.pivot(index="model_id", columns="metric",
                     values=["delta_ours_minus", "p_paired_t", "ours_better"])
    TW.columns = [f"{b}_{a}" for a, b in TW.columns]
    T = T.join(TW)
    T = T.join(PL[[c for c in mets if c in PL] + ["realfar@ridgeFAR"]].add_suffix("_pooled"))
    T.insert(0, "ours", T.index == ours)
    T["n_points_per_model"] = int(len(keep))
    T = T.sort_values("roc_auc", ascending=False)
    tg = W.tag_of(ours)
    T.to_csv(RES / f"alarm_equalfar_P1b{tg}.csv")
    S.to_csv(RES / f"alarm_equalfar_P1b{tg}_season.csv", index=False)

    # 곡선 (시즌 풀링, s 척도)
    cur = []
    for m in models:
        g = te_all[te_all.model_id == m]
        g = g.set_index(W.CELL).loc[g.set_index(W.CELL).index.isin(keep)].reset_index()
        thr = _thr(g, ctx); lab = g.y_true.values >= thr; s = g.y_pred.values / thr
        fpr, tpr, th = roc_curve(lab, s)
        cur.append(pd.DataFrame(dict(model_id=m, curve="roc", x_fpr_or_recall=fpr, y_tpr_or_prec=tpr, thr_mult=th)))
        pr, rc, th2 = precision_recall_curve(lab, s)
        cur.append(pd.DataFrame(dict(model_id=m, curve="pr", x_fpr_or_recall=rc[:-1], y_tpr_or_prec=pr[:-1], thr_mult=th2)))
    pd.concat(cur).to_csv(RES / f"alarm_equalfar_P1b{tg}_curves.csv", index=False)

    pd.set_option("display.width", 260, "display.max_columns", 40)
    print(f"ours = {ours}\n평가점 {len(keep)}개/모델, 시즌 {len(folds)}개; 사건=y≥학습q75, 점수=y_pred/q75\n")
    print("=== [운영] cal 적합 배수 (FAR 목표 0.15) — 시즌 평균 / 풀링 ===")
    print(T[["rec_mfar", "far_mfar", "prec_mfar", "rec_mfar_pooled", "far_mfar_pooled",
             "prec_mfar_pooled"]].round(3).to_string())
    print("\n=== [오라클·기술] 테스트 실현 FAR 고정 재현율 — 시즌 평균 ===")
    c = [f"rec@far{int(f*100):02d}" for f in FARS] + ["rec@ridgeFAR", "ridgeFAR_target", "realfar@ridgeFAR", "rec@oursFAR"]
    print(T[c].round(3).to_string())
    print("\n=== [임계 무관] 판별력 — 시즌 평균 ===")
    print(T[["roc_auc", "pr_auc", "roc_auc_raw", "pr_auc_raw", "auc_cell", "prauc_cell",
             "roc_auc_pooled", "pr_auc_pooled", "auc_cell_pooled"]].round(3).to_string())
    print("\n=== 제안 − 비교 (시즌 쌍대 t, n=4; 부호 = 제안이 나은 시즌 수) ===")
    show = ["rec_mfar", "rec@far10", "rec@far15", "rec@ridgeFAR", "roc_auc", "pr_auc", "auc_cell", "prauc_cell"]
    tt = tests[tests.metric.isin(show)].copy()
    tt["cell"] = [f"{a:+.3f} (p={p:.2f}, {b})" for a, p, b in
                  zip(tt.delta_ours_minus, tt.p_paired_t, tt.ours_better)]
    print(tt.pivot(index="model_id", columns="metric", values="cell")[show].to_string())
    print("\n=== 시즌별 cal 적합 운영점 실현 FAR ===")
    print(S.pivot(index="model_id", columns="fold", values="far_mfar").round(3).to_string())
    return T, S


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else W.DEFAULT_OURS)
