"""사후 보정 대조군 (리뷰 §1·§2 조건 E) — **재학습 없이** MSE 예측만 변환한다.

"제안 손실의 효과는 예측을 위로 미는 것과 구별되는가?"에 답하려면,
같은 MSE 모델의 예측에 아래 변환을 가한 대조군이 반드시 있어야 한다.
모든 보정 계수는 **튜닝 시즌(val)** 에서만 추정하고 cal·test 구간에 적용한다.
cal에서 추정하면 이 조건만 cal을 두 번(보정계수 + 작동점) 쓰게 되어 다른 조건과
구간의 역할이 비대칭해진다. val에서 추정해야 **모든 조건이 cal을 작동점·확률화에만**
쓰는 대칭이 유지된다 (리뷰 §4).

  E1_shift      전역 가산 보정        ŷ + δ,      δ = mean(y − ŷ)|val
  E2_shift_hi   고ILI 조건부 가산 보정 ŷ + δ_hi,   δ_hi = mean(y − ŷ)|val, ŷ ≥ q90(train)
                                       (제안 손실의 '구간 조건부 상향'과 가장 가까운 무학습 대응물)
  E3_linear     선형 재보정           a·ŷ + b,    (a,b) = OLS(y ~ ŷ)|val
  E4_qmap       분위수 사상           F_y^-1(F_ŷ(ŷ)),  경험분포 기반 (셀 내부에서 단조)

단조성과 AUC — **주의해서 읽어야 하는 부분**
  보정 계수는 (family, seed, fold, age_group, horizon) **셀 단위로** 적합된다.
  운영상 타당한 선택이지만(예보 시점에 시즌·연령·호라이즌은 모두 알려져 있다),
  그 결과 E1·E4는 **셀 안에서만 단조**이고 셀을 합치면 단조가 아니다.
  따라서 셀을 모두 합쳐 계산한 ROC-AUC(`auc`)는 사후 보정으로도 바뀔 수 있다.
  실제로 바뀐다 — 그것은 '셀 간 눈금이 맞춰진' 효과이지 순위 매김 능력의 개선이 아니다.

  순수한 판별력 비교는 `eval_ext.auc_cell`(셀 내부 AUC의 평균)로 한다.
  이 값은 E1~E4에서 원본(A_mse)과 **정의상 같다**. 제안 손실이 `auc_cell`에서 앞선다면
  그것만은 사후 보정으로 복제 불가능하다. 앞서지 못한다면 이득은 E1~E4로 대체 가능하다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_ext import _fold_ctx
from train import RES

MIN_N = 8


def _fit_apply(fit_df: pd.DataFrame, tgt: pd.DataFrame, hi_thr: float):
    """튜닝 시즌에서 계수를 추정해 대상 구간(cal·test) 예측에 적용."""
    yc, pc = fit_df.y_true.values, fit_df.y_pred.values
    pt = tgt.y_pred.values
    out = {}
    # E1 전역 가산
    out["E1_shift"] = pt + (np.mean(yc - pc) if len(yc) >= MIN_N else 0.0)
    # E2 고ILI 조건부 가산 (예측이 고구간일 때만 보정 — 운영상 실행 가능한 규칙)
    m = pc >= hi_thr
    d_hi = np.mean(yc[m] - pc[m]) if m.sum() >= MIN_N else out["E1_shift"][0] - pt[0] if len(pt) else 0.0
    out["E2_shift_hi"] = np.where(pt >= hi_thr, pt + d_hi, pt)
    # E3 선형 재보정
    if len(yc) >= MIN_N and np.std(pc) > 1e-6:
        a, b = np.polyfit(pc, yc, 1)
    else:
        a, b = 1.0, 0.0
    out["E3_linear"] = a * pt + b
    # E4 분위수 사상 (단조)
    if len(yc) >= MIN_N:
        r = (np.searchsorted(np.sort(pc), pt, side="right")) / (len(pc) + 1.0)
        out["E4_qmap"] = np.quantile(np.sort(yc), np.clip(r, 0.0, 1.0))
    else:
        out["E4_qmap"] = pt.copy()
    return {k: np.clip(v, 0, None) for k, v in out.items()}


def _name(src, e):
    """A_mse에서 파생한 보정은 기존 이름(E1_shift 등)을 유지하고,
    다른 조건에서 파생한 보정은 '원조건+보정' 으로 부른다 (예: proposed_L2+E1_shift)."""
    return e if src == "A_mse" else f"{src}+{e}"


def main(proto="P1_realtime", src_conditions=("A_mse",)):
    """src_conditions의 **각** 조건 예측에 같은 사후 보정을 적용한다.

    A_mse에만 보정을 적용하면 "MSE+보정" 대 "제안 손실(보정 없음)"만 비교하게 된다.
    공정하려면 제안 손실에도 **똑같이** 보정을 적용해 "MSE+보정" 대 "제안 손실+보정"을 봐야 한다.
    보정 후에도 제안 손실이 앞선다면, 그 차이는 출력 수준이 아니라 학습이 준 것이다.
    """
    srcs = sorted(RES.glob(f"preds_losszoo_{proto}*.csv"))
    if not srcs:
        raise SystemExit(f"preds_losszoo_{proto}*.csv 없음")
    d = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in srcs], ignore_index=True)
    d = d[d.condition.isin(src_conditions)]
    if len(d) == 0:
        raise SystemExit(f"condition={src_conditions} 행이 없음")
    ctx = _fold_ctx()
    keys = ["condition", "family", "seed", "fold", "age_group", "horizon"]
    rows = []
    for k, g in d.groupby(keys):
        src, fam, seed, fold, age, h = k
        fit_df = g[g.split == "val"].sort_values("target_idx")
        if len(fit_df) == 0:
            continue
        hi = ctx[(fold, age)]["high"]
        # cal·test 둘 다 변환해 저장한다 — cal이 있어야 작동점·확률화 절차가 다른 조건과 동일해진다
        for split in ("cal", "test"):
            tgt = g[g.split == split].sort_values("target_idx")
            if len(tgt) == 0:
                continue
            for name, yp in _fit_apply(fit_df, tgt, hi).items():
                t = tgt.copy()
                t["y_pred"] = yp
                t["condition"] = _name(src, name)
                t["loss"] = f"{t['loss'].iloc[0]}+posthoc"
                t["model"] = f"{fam}__{_name(src, name)}"
                rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    p = RES / f"preds_posthoc_{proto}.csv"
    out.to_csv(p, index=False)
    for c, g in out.groupby("condition"):
        print(f"  {c:12s} testMAE={np.abs(g.y_pred-g.y_true).mean():7.4f}  n={len(g)}")
    print(f"저장 → {p.name} ({len(out)} rows)")
    return out


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else "P1_realtime"
    srcs = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("A_mse",)
    main(proto, srcs)
