"""손실함수 대조 실험 (리뷰 §1·§2) — 동일 백본·동일 분할·동일 시드, **목적함수만 교체**.

핵심 질문 (원고에서 바뀐 부분)
  기존:  "제안 손실이 피크 편향을 줄이는가?"           → 설계상 자명
  수정:  "제안 손실은 단순 상향 이동(additive shift)·임계 조정·분위수 회귀와 비교해
          판별력(ROC/PR-AUC)·보정(Brier/calibration)·피크 타이밍을 개선하는가?"

조건 (리뷰 §2의 A~E에 대응)
  A  mse            순수 MSE                       — 대조 기준
  B  weight_hi      고ILI 표본 가중 (방향 무관)     — '가중'만의 효과
  C  pinball_q      분위수 회귀 q=0.75 / 0.9        — 원칙적 상향 예측 대안
  C' asym_mse/mae   전역 비대칭 (구간 조건 없음)    — '비대칭'만의 효과
  C" focal          오차 크기 가중                  — '어려운 표본 강조'만의 효과
  D  proposed       구간 조건부 비대칭 (본 논문)
  E  post-hoc       posthoc.py 가 A의 예측을 변환해 생성 (학습 불필요)

λ는 **사전에 고정**한다(docs/preregistration.md). 지표별로 유리한 λ를 고르지 않기 위해
λ∈{0.4, 2.0} 두 값을 모든 가중형 손실에 **동일하게** 적용하고 전부 보고한다.

분할은 nested 4분할(train/tune/cal/test)을 쓴다 — 보정 전용 시즌 분리(리뷰 §4).
예측은 val·cal·test 세 구간 모두 저장한다. 구간의 역할을 조건 간 **대칭**으로 고정하기 위함이다.
  val : 예보기 구성 (조기종료 + 사후보정 계수 추정)
  cal : 작동점(경보 임계)·잔차 기반 확률화 — **모든 조건이 동일하게** 여기서만 추정
  test: 평가 전용
"""
import sys, time, os, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import dl_baselines as DB
from train import RES
import protocol as P

FAMILIES = ("dlinear", "nlinear", "lstm", "gru")
LAMS = (0.4, 2.0)                      # 사전 고정 (사후 선택 금지)
WEIGHTED = ("weight_hi", "asym_mse", "asym_mae", "focal", "proposed")


def conditions(lams=LAMS):
    """(조건명, TrainConfig kwargs) 목록."""
    C = [("A_mse", dict(loss_name="mse", peak_area_weight=0.0))]
    for q in (0.75, 0.9):
        C.append((f"C_pinball{int(q*100)}",
                  dict(loss_name="pinball", pinball_q=q, peak_area_weight=0.0)))
    for lam in lams:
        for ln in WEIGHTED:
            C.append((f"{ln}_L{lam:g}", dict(loss_name=ln, peak_area_weight=lam)))
    return C


def main(families=FAMILIES, seeds=(0, 1, 2), proto=P.PRIMARY, lams=LAMS, conds=None,
         tag=""):
    base = dict(anchor=True, protocol=proto, nested_folds=True)
    out, t0 = [], time.time()
    todo = conditions(lams)
    if conds:
        todo = [(n, c) for n, c in todo if n in set(conds)]
    print(f"프로토콜={proto} 조건={len(todo)}개 계열={len(families)} 시드={seeds}", flush=True)
    for cname, ckw in todo:
        for fam in families:
            t1 = time.time()
            df = DB.main(names=[fam], seeds=seeds, base_cfg={**base, **ckw},
                         splits=("val", "cal", "test"), save=False)
            if len(df) == 0:
                print(f"  !! {fam}/{cname} 빈 결과", flush=True); continue
            df["family"] = fam; df["condition"] = cname
            df["loss"] = ckw["loss_name"]
            df["lam"] = ckw.get("peak_area_weight", 0.0)
            df["q"] = ckw.get("pinball_q", np.nan)
            df["protocol"] = proto
            df["model"] = fam + "__" + cname
            out.append(df)
            te = df[df.split == "test"]
            print(f"  >> {fam:8s} {cname:16s} testMAE={np.abs(te.y_pred-te.y_true).mean():7.4f} "
                  f"({time.time()-t1:.0f}s, 총 {time.time()-t0:.0f}s)", flush=True)
            d = pd.concat(out, ignore_index=True)
            d.to_csv(RES / f"preds_losszoo_{proto}{tag}.csv", index=False)
    d = pd.concat(out, ignore_index=True)
    p = RES / f"preds_losszoo_{proto}{tag}.csv"
    d.to_csv(p, index=False)
    print(f"저장 → {p.name} ({len(d)} rows)")
    return d


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else P.PRIMARY
    fams = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2].strip() else FAMILIES
    sd = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (0, 1, 2)
    cd = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5].strip() else None
    tg = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4].strip() else ""
    main(fams, sd, proto, conds=cd, tag=tg)
