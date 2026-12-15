"""통계·ML 베이스라인을 개정 프로토콜로 재실행 — 제안 모델과 **같은 조건**에서 비교하기 위함.

기존 baselines.py / tune_baselines.py 와 달라진 점
  1. 발표 지연(protocol.py) 반영
     - 입력 피처는 FoldData(lag_map=...)가 시프트한다 (DL 모델과 동일).
     - 관측치를 직접 쓰는 규칙형 모델(persistence·drift·seasonal_naive·SARIMA)은
       원점 t에서 **y(t−d)까지만** 안다 (d = ILI 발표 지연). 기존 구현은 y(t)를 썼다.
  2. nested 4분할 (train / tune / cal / test)
     - 학습은 train + tune(val). **cal은 적합에 쓰지 않는다** — 작동점 정합 전용.
     - 예측은 cal·test 두 구간을 저장한다 (eval_ext가 cal에서 경보 임계를 맞춘다).
  3. 출력 형식을 손실 대조 파일과 맞췄다 (family=모델명, condition="baseline", seed=0).
     결정적 모델이므로 시드는 하나다.

튜닝판(*_tuned)은 results/baseline_tuned_params.json 의 파라미터를 그대로 쓴다.
그 파라미터는 **폴드 전체의 검증 시즌을 합쳐** 고른 것이라, 한 폴드의 검증 시즌이
다른 폴드의 테스트 시즌과 겹친다(약한 누수). 제안 모델의 BEST_CONFIG도 같은 방식으로
골랐으므로 양쪽 조건은 대칭이다. 논문 한계에 명시한다.
"""
import os
# BLAS·OpenMP 스레드를 import 전에 1로 고정 — 프로세스 병렬과 중첩되면 코어를 과점한다.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
from dataset import FoldData, AGE_GROUPS, MAX_H
from splits import make_folds
import protocol as P
import epi_models as EPI

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
SPLITS = ("cal", "test")
TUNED = json.loads((RES / "baseline_tuned_params.json").read_text())


def _rows(model, fold, fd, h, split, taus, yp):
    return [dict(model=model, fold=fold, age_group=fd.age, horizon=h, target_idx=int(a),
                 split=split, date=pd.Timestamp(fd.dates[a]), y_true=float(fd.y[a]),
                 y_pred=float(p), seed=0)
            for a, p in zip(taus, yp)]


# ------------------------------------------------------------ 규칙형 (Tier 0)
def naive(fd, fold_id, kind, d):
    out = []
    for split in SPLITS:
        for h in range(1, MAX_H + 1):
            t, tau = fd.test_targets(h, split)
            if len(t) == 0:
                continue
            last = t - d                                   # 원점에서 마지막으로 발표된 주
            if kind == "persistence":
                yp = fd.y[last]
            elif kind == "drift":
                yp = fd.y[last] + (h + d) * (fd.y[last] - fd.y[last - 1])
            elif kind == "seasonal_naive":
                src = tau - 52
                ok = (src >= 0) & fd.valid[np.clip(src, 0, None)]
                yp = np.where(ok, fd.y[np.clip(src, 0, None)], fd.y[last])
            elif kind == "hist_avg":
                tr = fd.df.iloc[fd.tr_idx]
                wk = tr.groupby("iso_week")["ili"].mean(); gm = tr["ili"].mean()
                yp = np.array([wk.get(fd.iso_week[j], gm) for j in tau])
            yp = np.where(np.isfinite(yp), yp, fd.y[last])
            out += _rows(kind, fold_id, fd, h, split, tau, np.clip(yp, 0, None))
    return out


# ------------------------------------------------------------ 회귀형 (Tier 1)
def regress_val_honest(fd, fold_id, kind, anchor, params, name):
    """**train만으로** 적합해 검증(val) 시즌을 예측한다 — 결합 가중치 선택 전용 (사전등록 D11).

    본 예측(regress)은 train+val로 적합하므로 그 모델의 val 예측은 자기 학습 데이터다.
    그대로 쓰면 베이스라인이 실제보다 좋아 보여 결합 가중치가 베이스라인 쪽으로 쏠린다.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    tr_o, tr_X, tr_Y = fd.windows("train")
    if len(tr_o) < 8:
        return []
    flat = lambda A: A.reshape(len(A), -1)
    Xtr = flat(tr_X); Ytr = tr_Y
    ili_i = fd.features.index("ili")
    Atr = tr_X[:, -1, ili_i]
    sc = StandardScaler().fit(Xtr); Xtr_s = sc.transform(Xtr)
    out = []
    for h in range(1, MAX_H + 1):
        y = Ytr[:, h - 1] - (Atr if anchor else 0.0)
        m = (Ridge(**params).fit(Xtr_s, y) if kind == "ridge"
             else lgb.LGBMRegressor(verbose=-1, random_state=0, n_jobs=1, **params).fit(Xtr_s, y))
        t, tau = fd.test_targets(h, "val")
        if len(t) == 0:
            continue
        Xte = fd.window_at(t)
        yp = m.predict(sc.transform(flat(Xte))) + (Xte[:, -1, ili_i] if anchor else 0.0)
        out += _rows(name, fold_id, fd, h, "val", tau, np.clip(yp, 0, None))
    return out


def regress(fd, fold_id, kind, anchor, params, name):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    tr_o, tr_X, tr_Y = fd.windows("train")
    va_o, va_X, va_Y = fd.windows("val")
    if len(tr_o) < 8:
        return []
    flat = lambda A: A.reshape(len(A), -1)
    Xtr = np.concatenate([flat(tr_X), flat(va_X)]) if len(va_o) else flat(tr_X)
    Ytr = np.concatenate([tr_Y, va_Y]) if len(va_o) else tr_Y
    ili_i = fd.features.index("ili")          # 지연 시프트된 열 → 원점에서 알려진 마지막 ILI
    Atr = (np.concatenate([tr_X[:, -1, ili_i], va_X[:, -1, ili_i]])
           if len(va_o) else tr_X[:, -1, ili_i])
    sc = StandardScaler().fit(Xtr); Xtr_s = sc.transform(Xtr)
    models = {}
    for h in range(1, MAX_H + 1):
        y = Ytr[:, h - 1] - (Atr if anchor else 0.0)
        if kind == "ridge":
            models[h] = Ridge(**params).fit(Xtr_s, y)
        else:
            # n_jobs=1: 프로세스 병렬로 돌리므로 모델 내부 스레드는 1개로 묶는다.
            # 기본값(-1)이면 프로세스마다 코어 전체를 잡아 공유 서버를 과부하시킨다(부하 540 관측).
            models[h] = lgb.LGBMRegressor(verbose=-1, random_state=0, n_jobs=1,
                                          **params).fit(Xtr_s, y)
    out = []
    for split in SPLITS:
        for h in range(1, MAX_H + 1):
            t, tau = fd.test_targets(h, split)
            if len(t) == 0:
                continue
            Xte = fd.window_at(t)
            yp = models[h].predict(sc.transform(flat(Xte)))
            yp = yp + (Xte[:, -1, ili_i] if anchor else 0.0)
            out += _rows(name, fold_id, fd, h, split, tau, np.clip(yp, 0, None))
    return out


def sarima(fd, fold_id, d):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    hist = np.sort(np.concatenate([fd.tr_idx, fd.va_idx]))
    yh = fd.y[hist]; yh = yh[np.isfinite(yh)]
    if len(yh) < 60:
        return []
    try:
        res = SARIMAX(yh, order=(2, 1, 1), seasonal_order=(1, 0, 0, 52),
                      enforce_stationarity=False, enforce_invertibility=False
                      ).fit(disp=False, maxiter=100)
    except Exception:
        return []
    out = []
    for split in SPLITS:
        for h in range(1, MAX_H + 1):
            t, tau = fd.test_targets(h, split)
            preds = []
            for ti in t:
                last = ti - d
                obs = fd.y[:last + 1][fd.valid[:last + 1]]     # 발표된 관측만 조건부로 사용
                try:
                    preds.append(float(res.apply(obs, refit=False).forecast(h + d)[-1]))
                except Exception:
                    preds.append(float(fd.y[last]))
            if preds:
                out += _rows("sarima", fold_id, fd, h, split, tau, np.clip(preds, 0, None))
    return out


# ------------------------------------------------------------ 실행
RIDGE0 = dict(alpha=10.0)
LGB0 = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
            subsample=0.8, colsample_bytree=0.8)


def _rw(fold_id):
    """epi_models용 어댑터 — (name, fd, h, split, taus, yp) 서명을 _rows에 맞춘다."""
    return lambda name, fd, h, split, taus, yp: _rows(name, fold_id, fd, h, split, taus, yp)


def _job(args):
    fold, age, proto, models = args
    d = P.PROTOCOLS[proto]["ili"]
    fd = FoldData(fold, age, seq_len=16, lag_map=P.lag_map_of(proto))
    spec = {
        "persistence":           lambda: naive(fd, fold.fold_id, "persistence", d),
        "drift":                 lambda: naive(fd, fold.fold_id, "drift", d),
        "seasonal_naive":        lambda: naive(fd, fold.fold_id, "seasonal_naive", d),
        "hist_avg":              lambda: naive(fd, fold.fold_id, "hist_avg", d),
        "ridge":                 lambda: regress(fd, fold.fold_id, "ridge", False, RIDGE0, "ridge"),
        "ridge_anchor":          lambda: regress(fd, fold.fold_id, "ridge", True, RIDGE0, "ridge_anchor"),
        "lightgbm":              lambda: regress(fd, fold.fold_id, "lightgbm", False, LGB0, "lightgbm"),
        "lightgbm_anchor":       lambda: regress(fd, fold.fold_id, "lightgbm", True, LGB0, "lightgbm_anchor"),
        "ridge_anchor_tuned":    lambda: regress(fd, fold.fold_id, "ridge", True,
                                                 TUNED["ridge_anchor_tuned"]["params"], "ridge_anchor_tuned"),
        "lightgbm_tuned":        lambda: regress(fd, fold.fold_id, "lightgbm", False,
                                                 TUNED["lightgbm_tuned"]["params"], "lightgbm_tuned"),
        "lightgbm_anchor_tuned": lambda: regress(fd, fold.fold_id, "lightgbm", True,
                                                 TUNED["lightgbm_anchor_tuned"]["params"], "lightgbm_anchor_tuned"),
        "sarima":                lambda: sarima(fd, fold.fold_id, d),
        # --- 인플루엔자 특화 (사전등록 D20) ---
        "serfling":     lambda: EPI.serfling(fd, d, SPLITS, MAX_H, _rw(fold.fold_id)),
        "serfling_ar":  lambda: EPI.serfling(fd, d, SPLITS, MAX_H, _rw(fold.fold_id),
                                             name="serfling_ar", use_ar=True),
        "ets":          lambda: EPI.ets(fd, d, SPLITS, MAX_H, _rw(fold.fold_id)),
        "seir_eakf":    lambda: EPI.seir_eakf(fd, d, SPLITS, MAX_H, _rw(fold.fold_id)),
        # 결합용 검증 예측 (train만 적합) — 이름 뒤에 @valfit 을 붙여 본 예측과 구분한다
        "ridge_anchor_tuned@valfit": lambda: regress_val_honest(
            fd, fold.fold_id, "ridge", True, TUNED["ridge_anchor_tuned"]["params"],
            "ridge_anchor_tuned@valfit"),
        "lightgbm_anchor_tuned@valfit": lambda: regress_val_honest(
            fd, fold.fold_id, "lightgbm", True, TUNED["lightgbm_anchor_tuned"]["params"],
            "lightgbm_anchor_tuned@valfit"),
    }
    rows, errs = [], []
    for m in models:
        try:
            rows += spec[m]()
        except Exception as e:
            errs.append(f"{m} {fold.fold_id} {age}: {type(e).__name__}: {e}")
    return rows, errs


ALL = ["persistence", "drift", "seasonal_naive", "hist_avg", "ridge", "ridge_anchor",
       "lightgbm", "lightgbm_anchor", "ridge_anchor_tuned", "lightgbm_tuned",
       "lightgbm_anchor_tuned", "sarima",
       "serfling", "serfling_ar", "ets", "seir_eakf",
       # 결합 가중치 선택용 검증 예측 (val 행만 생성)
       "ridge_anchor_tuned@valfit", "lightgbm_anchor_tuned@valfit"]


def main(proto=P.PRIMARY, models=ALL, workers=16):
    t0 = time.time()
    jobs = [(f, a, proto, models) for f in make_folds(nested=True) for a in AGE_GROUPS]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r, errs in ex.map(_job, jobs):
            rows += r
            for e in errs:
                print("  !!", e, flush=True)
    df = pd.DataFrame(rows)
    df["family"] = df["model"]; df["condition"] = "baseline"; df["protocol"] = proto
    p = RES / f"preds_baselines_{proto}.csv"
    df.to_csv(p, index=False)
    te = df[df.split == "test"]
    print((te.assign(ae=(te.y_pred - te.y_true).abs()).groupby("model").ae.mean()
           .sort_values().round(3).to_string()))
    print(f"저장 → {p.name} ({len(df)} rows, {df.model.nunique()} 모델, {time.time()-t0:.0f}s)")
    return df


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else P.PRIMARY
    ms = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2].strip() else ALL
    main(proto, ms)
