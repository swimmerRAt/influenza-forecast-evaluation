"""베이스라인에 **동일한 peak-aware 손실**을 이식해 비교.

목적: "손실이 좋은 것이지 제안 모델이 좋은 게 아니다"라는 지적을 선제 차단.
동일 손실을 주고도 제안 모델이 피크 지표에서 앞서야 아키텍처의 기여를 주장할 수 있다.

이식 대상:
  (a) LightGBM(anchor) — 커스텀 objective로 peak_aware_loss의 가중 구조를 그대로 재현
  (b) 딥러닝 베이스라인 — MSELoss를 peak_aware_loss로 교체 (dl_baselines.py 옵션)

peak_aware_loss의 유효 표본 가중:
    w_i = 1                                        (기본 MSE)
        + λ · 1                    if 고ILI & 과소예측
        + λ · overestimate_weight  if 저ILI & 과대예측
        + λ · 0.5                  if 중간 구간
  (λ = peak_area_weight)
"""
import sys, time, os, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import lightgbm as lgb

from dataset import FoldData, AGE_GROUPS, MAX_H
from splits import make_folds
from baselines import _rows, _flat, RES

SEQ_LEN = 16
# 튜닝된 lightgbm_anchor 설정을 그대로 사용 (공정 비교)
import json
_tp = RES / "baseline_tuned_params.json"
TUNED = json.loads(_tp.read_text())["lightgbm_anchor_tuned"]["params"] if _tp.exists() else dict(
    n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5)


def make_peak_objective(hi_thr, lo_thr, lam, over_w, anchor_offset):
    """peak_aware_loss와 동일한 가중 구조의 LightGBM 커스텀 objective."""
    def obj(y_true, y_pred):
        # sklearn API: (y_true, y_pred) 배열을 받아 (grad, hess) 반환
        # 원단위 ILI 수준으로 되돌려 구간 판정 (anchor 모드에서도 의미 보존)
        lvl_t = y_true + anchor_offset
        lvl_p = y_pred + anchor_offset
        hi = lvl_t >= hi_thr
        lo = lvl_t < lo_thr
        mid = ~hi & ~lo
        under = lvl_p < lvl_t
        w = np.ones_like(y_true)
        w += lam * (hi & under)
        w += lam * over_w * (lo & ~under)
        w += lam * 0.5 * mid
        r = y_pred - y_true
        return 2.0 * w * r, 2.0 * w
    return obj


def run(lam=0.4, over_w=0.3, thr_q=0.85, name=None):
    name = name or f"lightgbm_anchor_peak{lam}"
    rows = []
    for fold in make_folds():
        for age in AGE_GROUPS:
            fd = FoldData(fold, age, seq_len=SEQ_LEN)
            tr_o, tr_X, tr_Y = fd.windows("train")
            va_o, va_X, va_Y = fd.windows("val")
            if len(tr_o) < 8: continue
            ili_i = fd.features.index("ili")
            Xtr = np.concatenate([_flat(tr_X), _flat(va_X)]) if len(va_o) else _flat(tr_X)
            Ytr = np.concatenate([tr_Y, va_Y]) if len(va_o) else tr_Y
            anc = np.concatenate([tr_X[:, -1, ili_i], va_X[:, -1, ili_i]]) if len(va_o) \
                else tr_X[:, -1, ili_i]
            # peak 구간 임계 — 학습 구간 원단위 ILI 기준 (제안 모델과 동일)
            hi_thr = float(np.quantile(Ytr, thr_q)); lo_thr = float(np.quantile(Ytr, 0.5))
            for h in range(1, MAX_H + 1):
                t_list, tau_list = fd.test_targets(h)
                if len(t_list) == 0: continue
                Xte = np.stack([fd.X[t - fd.L + 1:t + 1] for t in t_list])
                Xte = np.where(np.isfinite(Xte), Xte, fd.feat_median[None, None, :])
                ytr = Ytr[:, h - 1] - anc
                p = dict(TUNED); p.pop("n_estimators", None)
                m = lgb.LGBMRegressor(
                    n_estimators=TUNED.get("n_estimators", 300), verbose=-1, random_state=0,
                    objective=make_peak_objective(hi_thr, lo_thr, lam, over_w, anc), **p)
                m.fit(Xtr, ytr)
                yp = np.clip(m.predict(_flat(Xte)) + Xte[:, -1, ili_i], 0, None)
                rows += _rows(name, fold.fold_id, fd.age, h, tau_list,
                              fd.y[tau_list], yp, fd.dates[tau_list])
    return rows


def main(lams=(0.1, 0.4, 1.0)):
    out = []
    for lam in lams:
        t0 = time.time()
        r = run(lam=lam)
        df = pd.DataFrame(r); out.append(df)
        print(f"  >> lightgbm_anchor_peak{lam}  MAE={np.abs(df.y_pred-df.y_true).mean():7.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_csv(RES / "preds_baselines_peakloss.csv", index=False)
    print(f"저장 → preds_baselines_peakloss.csv ({len(d)} rows)")


if __name__ == "__main__":
    ls = tuple(float(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else (0.1, 0.4, 1.0)
    main(ls)
