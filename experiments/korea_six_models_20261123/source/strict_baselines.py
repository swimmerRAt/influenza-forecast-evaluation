"""엄격 재선택 — 튜닝 베이스라인 (리뷰 C2 대응, 2026-10-03).

기존 *_tuned 파라미터(baseline_tuned_params.json)는 전 폴드의 검증 시즌을 합쳐 한 번 골랐다.
그 검증 시즌 일부가 다른 폴드의 테스트 시즌이므로, 여기서는 **폴드마다 자기 tuning 시즌만으로**
다시 고른다.

  탐색   : tune_baselines.py와 같은 공간·Optuna TPE(seed 0)·30 trial
  목적   : 그 폴드의 train만으로 적합 → 그 폴드 val(=tuning) 시즌 MAE (6 연령군 × 4 호라이즌 합)
  프로토콜: 주 프로토콜(P1b_realtime) 지연 + nested 폴드 (원래 튜닝은 지연 없는 3분할이었다)
  최종 적합: baselines_rt.regress와 동일 (train+val 적합, cal·test 예측)
출력: results/preds_baselines_P1b_realtime_strict.csv, results/strict_baseline_params.json
모델명 뒤에 @strict 를 붙여 기존 예측과 구분한다.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from dataset import FoldData, AGE_GROUPS, MAX_H
from splits import make_folds
import protocol as P
import baselines_rt as B
from tune_baselines import _space, N_TRIALS

PROTO = P.PRIMARY
SPECS = [("ridge", True, "ridge_anchor_tuned"),
         ("lightgbm", True, "lightgbm_anchor_tuned"),
         ("lightgbm", False, "lightgbm_tuned")]


def _fit_predict(kind, params, Xtr, ytr, Xte):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    sc = StandardScaler().fit(Xtr)
    m = (Ridge(**params) if kind == "ridge"
         else lgb.LGBMRegressor(verbose=-1, random_state=0, n_jobs=1, **params))
    m.fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


def _fold_data(fold):
    data = []
    for age in AGE_GROUPS:
        fd = FoldData(fold, age, seq_len=16, lag_map=P.lag_map_of(PROTO))
        tr_o, tr_X, tr_Y = fd.windows("train")
        if len(tr_o) < 8:
            continue
        ili_i = fd.features.index("ili")
        flat = lambda A: A.reshape(len(A), -1)
        va = {}
        for h in range(1, MAX_H + 1):
            t, tau = fd.test_targets(h, "val")
            if len(t):
                Xv = fd.window_at(t)
                va[h] = (flat(Xv), Xv[:, -1, ili_i], fd.y[tau])
        data.append(dict(Xtr=flat(tr_X), Ytr=tr_Y, Atr=tr_X[:, -1, ili_i], va=va))
    return data


def _job(args):
    fold, kind, anchor, name = args
    data = _fold_data(fold)

    def objective(trial):
        params = _space(trial, kind)
        tot, n = 0.0, 0
        for d in data:
            for h, (Xv, Av, yv) in d["va"].items():
                ytr = d["Ytr"][:, h - 1] - (d["Atr"] if anchor else 0.0)
                pv = _fit_predict(kind, params, d["Xtr"], ytr, Xv)
                yp = np.clip(pv + (Av if anchor else 0.0), 0, None)
                tot += np.abs(yp - yv).sum(); n += len(yv)
        return tot / max(n, 1)

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    rows = []
    for age in AGE_GROUPS:
        fd = FoldData(fold, age, seq_len=16, lag_map=P.lag_map_of(PROTO))
        rows += B.regress(fd, fold.fold_id, kind, anchor, st.best_params, f"{name}@strict")
    return fold.fold_id, name, st.best_params, st.best_value, rows


def main(workers=12):
    t0 = time.time()
    jobs = [(f, k, a, n) for f in make_folds(nested=True) for (k, a, n) in SPECS]
    rows, params = [], {}
    with ProcessPoolExecutor(workers) as ex:
        for fid, name, bp, bv, r in ex.map(_job, jobs):
            rows += r
            params.setdefault(name, {})[fid] = dict(val_mae=bv, params=bp)
            print(f"  {fid} {name:24s} val={bv:.4f} {bp}", flush=True)
    df = pd.DataFrame(rows)
    df["family"] = df["model"]; df["condition"] = "baseline"; df["protocol"] = PROTO
    out = B.RES / f"preds_baselines_{PROTO}_strict.csv"
    df.to_csv(out, index=False)
    (B.RES / "strict_baseline_params.json").write_text(json.dumps(params, indent=1))
    print(f"저장 → {out.name} ({len(df)} rows, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
