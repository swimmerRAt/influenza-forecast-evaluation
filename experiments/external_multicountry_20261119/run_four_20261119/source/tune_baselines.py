"""베이스라인 하이퍼파라미터 튜닝 — 공정성 확보 (검토 §C1).

제안 모델은 검증셋에서 14개 설정을 탐색했으므로, ML 베이스라인에도 동일한 예산을 준다.
탐색은 **검증셋에서만** 수행하고, 확정된 설정으로 테스트를 1회 평가한다.
"""
import sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from dataset import FoldData, AGE_GROUPS, MAX_H
from splits import make_folds
from baselines import _rows, _flat, RES

N_TRIALS = 30
SEQ_LEN = 16


def _fold_arrays(fold, age, anchor):
    fd = FoldData(fold, age, seq_len=SEQ_LEN)
    tr_o, tr_X, tr_Y = fd.windows("train")
    va_o, va_X, va_Y = fd.windows("val")
    if len(tr_o) < 8 or len(va_o) < 4:
        return None
    ili_i = fd.features.index("ili")
    return dict(fd=fd, ili_i=ili_i,
                Xtr=_flat(tr_X), Ytr=tr_Y, Atr=tr_X[:, -1, ili_i],
                Xva=_flat(va_X), Yva=va_Y, Ava=va_X[:, -1, ili_i])


def _fit_predict(kind, params, Xtr, ytr, Xte):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    sc = StandardScaler().fit(Xtr)
    if kind.startswith("ridge"):
        m = Ridge(**params).fit(sc.transform(Xtr), ytr)
    else:
        m = lgb.LGBMRegressor(verbose=-1, random_state=0, **params).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


def _space(trial, kind):
    if kind.startswith("ridge"):
        return dict(alpha=trial.suggest_float("alpha", 1e-2, 1e3, log=True))
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 800, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        num_leaves=trial.suggest_int("num_leaves", 7, 63),
        min_child_samples=trial.suggest_int("min_child_samples", 3, 30),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    )


def tune(kind, anchor):
    """전 폴드·전 연령군의 검증 MAE 합을 목적함수로 하나의 설정을 고른다."""
    data = []
    for fold in make_folds():
        for age in AGE_GROUPS:
            d = _fold_arrays(fold, age, anchor)
            if d: data.append(d)

    def objective(trial):
        params = _space(trial, kind)
        tot, n = 0.0, 0
        for d in data:
            for h in range(1, MAX_H + 1):
                ytr = d["Ytr"][:, h - 1] - (d["Atr"] if anchor else 0.0)
                pv = _fit_predict(kind, params, d["Xtr"], ytr, d["Xva"])
                yv = np.clip(pv + (d["Ava"] if anchor else 0.0), 0, None)
                tot += np.abs(yv - d["Yva"][:, h - 1]).sum(); n += len(yv)
        return tot / max(n, 1)

    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return st.best_params, st.best_value


def evaluate(kind, anchor, params, name):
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
            for h in range(1, MAX_H + 1):
                t_list, tau_list = fd.test_targets(h)
                if len(t_list) == 0: continue
                Xte = np.stack([fd.X[t - fd.L + 1:t + 1] for t in t_list])
                Xte = np.where(np.isfinite(Xte), Xte, fd.feat_median[None, None, :])
                ytr = Ytr[:, h - 1] - (anc if anchor else 0.0)
                pv = _fit_predict(kind, params, Xtr, ytr, _flat(Xte))
                yp = np.clip(pv + (Xte[:, -1, ili_i] if anchor else 0.0), 0, None)
                rows += _rows(name, fold.fold_id, fd.age, h, tau_list,
                              fd.y[tau_list], yp, fd.dates[tau_list])
    return rows


def main():
    out, summary = [], {}
    for kind, anchor, name in [("lightgbm", False, "lightgbm_tuned"),
                               ("lightgbm", True, "lightgbm_anchor_tuned"),
                               ("ridge", True, "ridge_anchor_tuned")]:
        t0 = time.time()
        params, val = tune(kind, anchor)
        rows = evaluate(kind, anchor, params, name)
        df = pd.DataFrame(rows)
        out.append(df); summary[name] = dict(val_mae=val, params=params)
        print(f"  >> {name:24s} VAL={val:7.4f}  TEST={np.abs(df.y_pred-df.y_true).mean():7.4f}  "
              f"({time.time()-t0:.0f}s)\n     {params}", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_csv(RES / "preds_baselines_tuned.csv", index=False)
    (RES / "baseline_tuned_params.json").write_text(json.dumps(summary, indent=2))
    print(f"저장 → preds_baselines_tuned.csv ({len(d)} rows)")


if __name__ == "__main__":
    main()
