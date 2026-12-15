"""보고 지연 민감도 (설계서 §2.3) — "사후 적합(hindcast)" 지적에 대한 방어.

원점 t에서 예측할 때 각 변수를 실제로 알 수 있는가?

  D0_contemp   : detection_rate를 동시점(t)까지 사용   ← 현행. 보고 지연 0 가정
  D1_delay1    : detection_rate를 t-1까지만 사용        ← 1주 보고 지연 가정
  D2_none      : detection_rate 미사용                  ← 최악 가정
  D3_ili_delay1: ILI와 detection_rate 모두 t-1까지만    ← 완전 실시간 가정

D3는 ILI 자체의 보고 지연까지 반영한다. 이 경우 baseline(persistence 등)도
동일 조건이어야 공정하므로, 함께 재평가한다.

lag 피처가 이미 shift된 값이므로, 동시점 피처를 제거하면 정확히 "t-1까지만 관측" 이 된다.
"""
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FEATURES, FoldData, AGE_GROUPS, MAX_H
from splits import make_folds
from train import TrainConfig, run_config, RES

DR = ["detection_rate", "detection_rate_lag1", "detection_rate_lag2"]

VARIANTS = {
    # 이름: (피처 목록, 설명)
    "D0_contemp":    ([c for c in FEATURES], "detection_rate 동시점 사용 (현행)"),
    "D1_delay1":     ([c for c in FEATURES if c != "detection_rate"],
                      "detection_rate 1주 지연 (t-1까지)"),
    "D2_none":       ([c for c in FEATURES if c not in DR],
                      "detection_rate 미사용"),
    "D3_ili_delay1": ([c for c in FEATURES if c not in ("detection_rate", "ili", "delta_ili")],
                      "ILI·detection_rate 모두 1주 지연 (완전 실시간)"),
}

BASE_M = dict(pretrain_sources=["multi"])
BASE_T = dict(anchor=True)


def baseline_under_delay(name_suffix, ili_delay: int):
    """지연 조건에서의 persistence / seasonal naive — 모델과 동일 조건 비교용."""
    rows = []
    for fold in make_folds():
        for age in AGE_GROUPS:
            fd = FoldData(fold, age, seq_len=16)
            for h in range(1, MAX_H + 1):
                t_list, tau_list = fd.test_targets(h)
                if len(t_list) == 0: continue
                src = t_list - ili_delay
                ok = src >= 0
                yp = np.where(ok, fd.y[np.clip(src, 0, None)], fd.y[t_list])
                rows += [dict(model=f"persistence{name_suffix}", fold=fold.fold_id,
                              age_group=age, horizon=h, target_idx=int(a),
                              date=pd.Timestamp(d), y_true=float(b), y_pred=float(c), seed=0)
                         for a, d, b, c in zip(tau_list, fd.dates[tau_list],
                                               fd.y[tau_list], np.clip(yp, 0, None))]
    return rows


def main(names=None, seeds=(0, 1, 2)):
    names = names or list(VARIANTS)
    out = []
    for name in names:
        feats, desc = VARIANTS[name]
        tcfg = TrainConfig(**BASE_T)
        t0 = time.time()
        df = run_config(name, {**BASE_M, "_features": feats}, tcfg=tcfg,
                        seeds=seeds, splits=("test",))
        out.append(df)
        print(f"  >> {name:16s} MAE={np.abs(df.y_pred-df.y_true).mean():7.4f}  "
              f"[{len(feats)} feats] {desc}  ({time.time()-t0:.0f}s)", flush=True)

    # 완전 실시간 조건에서의 persistence (동일 조건 베이스라인)
    out.append(pd.DataFrame(baseline_under_delay("_delay1", 1)))

    d = pd.concat(out, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    d.to_csv(RES / f"preds_delay_{tag}.csv", index=False)
    print(f"저장 → preds_delay_{tag}.csv ({len(d)} rows)")
    return d


if __name__ == "__main__":
    ns = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1].strip() else None
    sd = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2)
    main(ns, sd)
