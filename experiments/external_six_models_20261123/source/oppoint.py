"""경보 작동점 전이 개선 (사전등록 D17 실험 1).

**문제** — 보정 시즌에서 FAR=0.15로 맞춘 임계가 다른 시즌으로 잘 전이되지 않는다.
실측(테스트 미사용): cal에서 0.150으로 맞춘 작동점이 튜닝 시즌에서 0.116~0.167로 흩어진다.
그 결과 보수적으로 전이된 모델은 재현율이 낮게 보고되고, 넘친 모델은 높게 보고된다.
같은 FAR에서 비교하면 순위가 달라지므로, 이는 모델 성능이 아니라 **보정 절차의 문제**다.

**후보 4종** (모두 모든 모델에 동일 적용)
  global    모델당 배수 1개 (현행)
  per_age   연령군마다 따로 배수를 맞춘다 — 연령군별 오차 규모가 다르다는 점을 반영
  prob      보정 잔차로 초과확률 P(y>=임계)을 만들고 확률에 임계를 건다 (스케일 불변)
  cal_plus  보정 시즌 + 튜닝 시즌 예측을 합쳐 배수를 추정 (표본 2배)

**선택 기준** — 튜닝 시즌의 FAR 전이 오차 |실제 FAR − 0.15| 의 모델 평균 최소. 테스트는 쓰지 않는다.
`cal_plus`는 튜닝 시즌을 추정에 쓰므로 선택 기준 산출에서 제외한다(자기 평가가 되므로).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

TARGET = E.TARGET_FAR
METHODS = ("global", "per_age", "prob", "cal_plus")


def _thr(sp, ctx):
    return np.array([ctx[(f, a)]["alarm"] for f, a in zip(sp.fold, sp.age_group)])


def _far_rec(lab, alarm):
    far = (alarm & ~lab).sum() / max((~lab).sum(), 1)
    rec = (alarm & lab).sum() / max(lab.sum(), 1)
    prec = (alarm & lab).sum() / max(alarm.sum(), 1)
    return float(far), float(rec), float(prec)


def _fit_mult(sp, ctx, target=TARGET):
    """FAR≈target이 되는 임계 배수 (이분 탐색)."""
    if len(sp) < 20:
        return 1.0
    thr = _thr(sp, ctx); lab = sp.y_true.values >= thr; y = sp.y_pred.values
    lo, hi = 0.2, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        far = ((y >= thr * mid) & ~lab).sum() / max((~lab).sum(), 1)
        lo, hi = (mid, hi) if far > target else (lo, mid)
    return 0.5 * (lo + hi)


def _resid_q(cal, ctx):
    """보정 잔차(표준화)를 호라이즌별로 모은다 — 초과확률 산출용."""
    sd = np.array([ctx[(f, a)]["sd"] for f, a in zip(cal.fold, cal.age_group)])
    r = (cal.y_true.values - cal.y_pred.values) / sd
    return {int(h): r[cal.horizon.values == h] for h in sorted(cal.horizon.unique())}


def _prob(sp, ctx, pool):
    sd = np.array([ctx[(f, a)]["sd"] for f, a in zip(sp.fold, sp.age_group)])
    need = (_thr(sp, ctx) - sp.y_pred.values) / sd
    out = np.full(len(sp), np.nan); hh = sp.horizon.values
    for h, r in pool.items():
        m = hh == h
        if m.sum() and len(r) >= 10:
            out[m] = (r[None, :] >= need[m][:, None]).mean(1)
    return np.where(np.isfinite(out), out, 0.0)


def alarms(method, fit, target_sp, ctx, extra=None, target=TARGET):
    """method에 따라 target_sp의 경보 여부를 반환. fit=보정용 구간, extra=추가 보정 자료."""
    thr = _thr(target_sp, ctx)
    if method == "global":
        return target_sp.y_pred.values >= thr * _fit_mult(fit, ctx)
    if method == "cal_plus":
        both = pd.concat([fit, extra], ignore_index=True) if extra is not None else fit
        return target_sp.y_pred.values >= thr * _fit_mult(both, ctx)
    if method == "per_age":
        out = np.zeros(len(target_sp), bool)
        for a in target_sp.age_group.unique():
            m_fit, m_tgt = fit.age_group == a, (target_sp.age_group == a).values
            mult = _fit_mult(fit[m_fit], ctx) if m_fit.sum() >= 20 else _fit_mult(fit, ctx)
            out[m_tgt] = target_sp.y_pred.values[m_tgt] >= thr[m_tgt] * mult
        return out
    if method == "prob":
        pool = _resid_q(fit, ctx)
        pf = _prob(fit, ctx, pool)
        lab_f = fit.y_true.values >= _thr(fit, ctx)
        # 보정 시즌에서 FAR=target이 되는 확률 임계
        neg = np.sort(pf[~lab_f])[::-1]
        k = int(np.floor(target * len(neg)))
        q = neg[k] if 0 <= k < len(neg) else 0.5
        return _prob(target_sp, ctx, pool) > q
    raise KeyError(method)


def evaluate(preds, ctx=None, models=None):
    """모델 × 방법별로 튜닝(val)·테스트 구간의 FAR·재현율을 낸다."""
    ctx = ctx or E._fold_ctx()
    d = preds.copy()
    d["model_id"] = d.family + " / " + d.condition
    rows = []
    for mid, g in d.groupby("model_id"):
        if models and mid not in models:
            continue
        cal, val, te = (g[g.split == s] for s in ("cal", "val", "test"))
        if len(cal) == 0 or len(te) == 0:
            continue
        for meth in METHODS:
            for nm, sp in (("val", val), ("test", te)):
                if len(sp) == 0:
                    continue
                al = alarms(meth, cal, sp, ctx, extra=val if meth == "cal_plus" else None)
                lab = sp.y_true.values >= _thr(sp, ctx)
                far, rec, prec = _far_rec(lab, al)
                rows.append(dict(model_id=mid, method=meth, split=nm,
                                 far=far, recall=rec, precision=prec,
                                 far_err=abs(far - TARGET)))
    return pd.DataFrame(rows)


def main(proto="P1_realtime"):
    ctx = E._fold_ctx()
    d = pd.read_csv(RES / f"preds_improve_{proto}_final.csv", parse_dates=["date"])
    R = evaluate(d, ctx)
    R.to_csv(RES / f"oppoint_{proto}.csv", index=False)
    pd.set_option("display.width", 220)
    sel = R[(R.split == "val") & (R.method != "cal_plus")]
    print("=== 선택 기준: 튜닝 시즌 FAR 전이 오차 |FAR − 0.15| (테스트 미사용) ===")
    print(sel.groupby("method")[["far", "far_err"]].mean().round(4).to_string())
    best = sel.groupby("method").far_err.mean().idxmin()
    print(f"\n→ 채택: {best}")
    print("\n=== 참고: 방법별 테스트 결과 (선택 후 1회 확인) ===")
    print(R[R.split == "test"].pivot_table(index="model_id", columns="method",
                                           values=["far", "recall"]).round(3).to_string())
    return R, best


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1_realtime")
