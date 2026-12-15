"""통계/ML 베이스라인 (설계서 §5 Tier 0–1)."""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from dataset import FoldData, FEATURES, AGE_GROUPS, MAX_H
from splits import make_folds

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"; RES.mkdir(exist_ok=True)


def _rows(model, fold, age, h, taus, yt, yp, dates):
    return [dict(model=model, fold=fold, age_group=age, horizon=h,
                 target_idx=int(a), date=pd.Timestamp(d), y_true=float(b), y_pred=float(c))
            for a, d, b, c in zip(taus, dates, yt, yp)]


# ------------------------------------------------------------------ Tier 0
def run_naive(fd: FoldData, fold_id: str, kind: str):
    out = []
    for h in range(1, MAX_H + 1):
        t_list, tau_list = fd.test_targets(h)
        if len(t_list) == 0: continue
        yt = fd.y[tau_list]
        if kind == "persistence":
            yp = fd.y[t_list]
        elif kind == "drift":
            yp = fd.y[t_list] + h * (fd.y[t_list] - fd.y[t_list - 1])
        elif kind == "seasonal_naive":
            src = tau_list - 52
            yp = np.where((src >= 0) & fd.valid[np.clip(src, 0, None)],
                          fd.y[np.clip(src, 0, None)], fd.y[t_list])
        elif kind == "hist_avg":
            tr = fd.df.iloc[fd.tr_idx]
            wk = tr.groupby("iso_week")["ili"].mean()
            gm = tr["ili"].mean()
            yp = np.array([wk.get(fd.iso_week[j], gm) for j in tau_list])
        yp = np.clip(yp, 0, None)
        out += _rows(kind, fold_id, fd.age, h, tau_list, yt, yp, fd.dates[tau_list])
    return out


# ------------------------------------------------------------------ Tier 1
def _flat(Xw):
    return Xw.reshape(len(Xw), -1)


def run_sklearn(fd: FoldData, fold_id: str, kind: str, anchor: bool = False):
    """anchor=True: y(t+h) - y(t) 를 예측 (제안 모델과 동일한 조건 부여 → 공정 비교)."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb

    tr_o, tr_X, tr_Y = fd.windows("train")
    va_o, va_X, va_Y = fd.windows("val")
    if len(tr_o) < 8: return []
    # 학습 = train + val (모델선택 없는 베이스라인은 둘 다 사용)
    Xtr = np.concatenate([_flat(tr_X), _flat(va_X)]) if len(va_o) else _flat(tr_X)
    Ytr = np.concatenate([tr_Y, va_Y]) if len(va_o) else tr_Y

    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr)
    ili_i = fd.features.index("ili")
    # anchor: 학습 창의 원점 ILI (마지막 시점)
    anc_tr = np.concatenate([tr_X[:, -1, ili_i], va_X[:, -1, ili_i]]) if len(va_o) else tr_X[:, -1, ili_i]

    out = []
    for h in range(1, MAX_H + 1):
        t_list, tau_list = fd.test_targets(h)
        if len(t_list) == 0: continue
        Xte = np.stack([fd.X[t - fd.L + 1: t + 1] for t in t_list])
        Xte = np.where(np.isfinite(Xte), Xte, fd.feat_median[None, None, :])
        Xte_s = sc.transform(_flat(Xte))
        ytr_h = Ytr[:, h - 1] - (anc_tr if anchor else 0.0)
        anc_te = Xte[:, -1, ili_i] if anchor else 0.0
        if kind == "ridge":
            m = Ridge(alpha=10.0).fit(Xtr_s, ytr_h)
            yp = m.predict(Xte_s)
        elif kind == "lightgbm":
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                  min_child_samples=5, subsample=0.8, colsample_bytree=0.8,
                                  verbose=-1, random_state=0).fit(Xtr_s, ytr_h)
            yp = m.predict(Xte_s)
        yp = np.clip(yp + anc_te, 0, None)
        name = kind + ("_anchor" if anchor else "")
        out += _rows(name, fold_id, fd.age, h, tau_list, fd.y[tau_list], yp, fd.dates[tau_list])
    return out


def run_sarima(fd: FoldData, fold_id: str):
    """시즌 시작 시점에 1회 적합 후, 매 origin마다 관측치를 append하며 재예측."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    hist_idx = np.concatenate([fd.tr_idx, fd.va_idx])
    y_hist = fd.y[hist_idx]
    y_hist = y_hist[np.isfinite(y_hist)]
    if len(y_hist) < 60: return []
    try:
        res = SARIMAX(y_hist, order=(2, 1, 1), seasonal_order=(1, 0, 0, 52),
                      enforce_stationarity=False, enforce_invertibility=False
                      ).fit(disp=False, maxiter=100)
    except Exception:
        return []
    out = []
    te_sorted = np.sort(fd.te_idx)
    for h in range(1, MAX_H + 1):
        t_list, tau_list = fd.test_targets(h)
        preds = []
        for t in t_list:
            # origin t까지의 관측 이력
            obs = fd.y[:t + 1][fd.valid[:t + 1]]
            try:
                r = res.apply(obs, refit=False)
                preds.append(float(r.forecast(h)[-1]))
            except Exception:
                preds.append(float(fd.y[t]))
        if not preds: continue
        yp = np.clip(np.array(preds), 0, None)
        out += _rows("sarima", fold_id, fd.age, h, tau_list, fd.y[tau_list], yp, fd.dates[tau_list])
    return out


BASELINES = {
    "persistence":    lambda fd, f: run_naive(fd, f, "persistence"),
    "drift":          lambda fd, f: run_naive(fd, f, "drift"),
    "seasonal_naive": lambda fd, f: run_naive(fd, f, "seasonal_naive"),
    "hist_avg":       lambda fd, f: run_naive(fd, f, "hist_avg"),
    "ridge":          lambda fd, f: run_sklearn(fd, f, "ridge"),
    "lightgbm":       lambda fd, f: run_sklearn(fd, f, "lightgbm"),
    "ridge_anchor":   lambda fd, f: run_sklearn(fd, f, "ridge", anchor=True),
    "lightgbm_anchor":lambda fd, f: run_sklearn(fd, f, "lightgbm", anchor=True),
    "sarima":         run_sarima,
}


def main(seq_len=16, models=None):
    models = models or list(BASELINES)
    rows = []
    for fold in make_folds():
        for age in AGE_GROUPS:
            fd = FoldData(fold, age, seq_len=seq_len)
            for name in models:
                try:
                    rows += BASELINES[name](fd, fold.fold_id)
                except Exception as e:
                    print(f"  !! {name} {fold.fold_id} {age}: {type(e).__name__}: {e}")
        print(f"  {fold.fold_id} 완료  (누적 {len(rows)} preds)")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "preds_baselines.csv", index=False)
    print(f"\n저장 → results/preds_baselines.csv  ({len(df)} rows, {df.model.nunique()} models)")
    return df


if __name__ == "__main__":
    main()
