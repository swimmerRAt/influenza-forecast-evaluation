"""기준선 진단 (2026-10-10, docs/plan_1010_superiority.md H1): Ridge-AT·GBM-AT 를 '학습 시즌만'으로 적합했을 때 vs 원래(학습+튜닝) 적합.

H1(데이터 동등화) 효과 크기를 가늠하기 위한 기준선 진단. PP-Former 설정 선택에는 쓰지 않는다.
alpha·LightGBM 파라미터는 strict_baseline_params.json(폴드별 튜닝값) 그대로.
"""
import sys, json, os
from pathlib import Path
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import numpy as np, pandas as pd
import eval_1006 as V
import model_compare as MC
import protocol as P
from dataset import FoldData, AGE_GROUPS
from splits import make_folds
from train import RES

PAR = json.loads((RES / "strict_baseline_params.json").read_text())
lm = P.lag_map_of("P1b_realtime")
flat = lambda A: A.reshape(len(A), -1)


def fit_models(kind, Xw, Yw, ili_i, params):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    F = flat(Xw); sc = StandardScaler().fit(F); Fs = sc.transform(F)
    A = Xw[:, -1, ili_i]
    ms = []
    for h in range(Yw.shape[1]):
        y = Yw[:, h] - A
        if kind == "ridge":
            ms.append(Ridge(**params).fit(Fs, y))
        else:
            ms.append(lgb.LGBMRegressor(verbose=-1, random_state=0, n_jobs=1, **params).fit(Fs, y))
    return sc, ms


def predict(m, X, h, ili_i):
    sc, ms = m
    return ms[h - 1].predict(sc.transform(flat(X))) + X[:, -1, ili_i]


rows = []
for f in make_folds(nested=True):
    for a in AGE_GROUPS:
        fd = FoldData(f, a, seq_len=16, lag_map=lm)
        ili_i = fd.features.index("ili")
        tr_o, tr_X, tr_Y = fd.windows("train")
        va_o, va_X, va_Y = fd.windows("val")
        for kind, key, name in [("ridge", "ridge_anchor_tuned", "ridgeAT_trainonly"),
                                ("lgb", "lightgbm_anchor_tuned", "gbmAT_trainonly")]:
            params = PAR[key][f.fold_id]["params"]
            m_tr = fit_models(kind, tr_X, tr_Y, ili_i, params)
            for split in ("val", "cal", "test"):
                for h in range(1, 5):
                    t, tau = fd.test_targets(h, split)
                    if not len(t):
                        continue
                    X = fd.window_at(t)
                    yp = np.clip(predict(m_tr, X, h, ili_i), 0, None)
                    rows += [dict(family=name, condition="diag", fold=f.fold_id, age_group=a, horizon=h,
                                  target_idx=int(k), split=split, date=pd.Timestamp(dt), y_true=float(yt),
                                  y_pred=float(v), seed=0)
                             for k, dt, yt, v in zip(tau, fd.dates[tau], fd.y[tau], yp)]
    print("fold done", f.fold_id, flush=True)

new = pd.DataFrame(rows)
new["model_id"] = new.family + " / " + new.condition
d, ctx, keep, s1 = V.build_common()
CELL = ["fold", "age_group", "horizon", "date"]
te = new[new.split == "test"]
te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
ids_old = [V.RID_S, V.GBM_S, V.PP_S1]
out = {}
for split, nd in [("test", te), ("cal", new[new.split == "cal"]), ("val", new[new.split == "val"])]:
    base = d[d.split == split]
    base = base[base.model_id.isin(ids_old)]
    x = pd.concat([base, nd], ignore_index=True)
    x = x.assign(split="test")   # season_metrics 가 test 구간만 집계하는 경우 대비
    M = MC.season_metrics(x, ctx)
    T = M.pivot(index="model_id", columns="fold", values="mae_z")
    T["mean"] = T.mean(1)
    print(f"\n=== {split} sMAE (n points per model) ===")
    print(x.groupby("model_id").size().to_string())
    print(T.round(4).to_string())
    out[split] = T.round(4).to_dict(orient="index")
(Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "diag1010_refit.json").write_text(json.dumps(out, indent=1))
