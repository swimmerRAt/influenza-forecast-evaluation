"""예측 결과 → 지표 집계 (설계서 §4.3)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FoldData, AGE_GROUPS, MAX_H
from splits import make_folds
import metrics as M

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"


def _fold_ctx(nested: bool = False):
    """(fold_id, age) → 학습 시계열 / 임계값 / z-score 통계 캐시.

    nested=True면 4분할(train/tune/cal/test)의 **학습 구간**으로 임계를 산출한다.
    개정판 실험은 보정 전용 시즌을 학습에서 뺐으므로, 평가 임계도 같은 학습 구간에서
    나와야 "모델이 본 자료로만 임계를 정했다"는 진술이 성립한다.

    z-score 분모는 **해당 폴드의 학습 구간**에서 산출한 뒤 고정한다.
    모델과 무관한 값이므로 모델 간 비교가 성립한다
    (LTSF 벤치마크가 학습셋 스케일러를 전 모델이 공유하는 것과 동일한 원리).
    """
    ctx = {}
    for f in make_folds(nested=nested):
        for a in AGE_GROUPS:
            fd = FoldData(f, a, seq_len=16)
            ctx[(f.fold_id, a)] = dict(y_train=fd.y_train,
                                       high=fd.high_threshold,
                                       alarm=fd.alarm_threshold,
                                       mu=float(np.nanmean(fd.y_train)),
                                       sd=float(np.nanstd(fd.y_train)) + 1e-8)
    return ctx


def cell_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    """셀 = (model, fold, age_group, horizon) 단위 지표."""
    ctx = _fold_ctx()
    rows = []
    for (mdl, fold, age, h), g in preds.groupby(["model", "fold", "age_group", "horizon"]):
        g = g.sort_values("target_idx")
        c = ctx[(fold, age)]
        r = M.evaluate_trajectory(g.y_true.values, g.y_pred.values, g.target_idx.values,
                                  c["y_train"], c["high"], c["alarm"])
        if r is None: continue
        # --- z-score 공간 지표 (LTSF 벤치마크 관례) ---
        zt = (g.y_true.values - c["mu"]) / c["sd"]
        zp = (g.y_pred.values - c["mu"]) / c["sd"]
        r["mae_z"] = M.mae(zt, zp)
        r["mse_z"] = float(np.mean((zp - zt) ** 2))
        r["rmse_z"] = float(np.sqrt(r["mse_z"]))
        # PCC는 선형 변환 불변 → 두 공간 동일 (검산용으로만 재계산)
        r.update(model=mdl, fold=fold, age_group=age, horizon=int(h))
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_weighted(cm: pd.DataFrame, by_horizon=False) -> pd.DataFrame:
    """셀 크기(예측 시점 수)로 가중한 집계 — 단순평균의 민감도 분석용.

    폴드별 예측 시점 수가 F5 116개 ~ F3/F4 312개로 2.7배 차이나므로,
    '시즌 동등 가중(단순평균)'과 '표본 가중'을 모두 보고한다.
    """
    keys = ["model", "horizon"] if by_horizon else ["model"]
    def wavg(g, col):
        v, w = g[col], g["n"]
        m = v.notna()
        return float(np.average(v[m], weights=w[m])) if m.any() else np.nan
    rows = []
    for k, g in cm.groupby(keys):
        d = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for out, col in [("MAE", "mae_z"), ("RMSE", "rmse_z"), ("MAPE", "mape"),
                         ("MAE_orig", "mae"), ("PeakWinMAE", "peak_win_mae"),
                         ("HighBias", "high_bias")]:
            d[out] = wavg(g, col)
        z = np.arctanh(np.clip(g["pcc"].dropna(), -0.999999, 0.999999))
        wz = g.loc[g["pcc"].notna(), "n"]
        d["PCC"] = float(np.tanh(np.average(z, weights=wz))) if len(z) else np.nan
        d["n_cells"] = len(g); d["n_points"] = int(g["n"].sum())
        rows.append(d)
    return pd.DataFrame(rows)


def summarize(cm: pd.DataFrame, by_horizon=True) -> pd.DataFrame:
    keys = ["model", "horizon"] if by_horizon else ["model"]
    agg = cm.groupby(keys).agg(
        # --- 주 지표 (논문 Table 2): MAE·RMSE는 z-score, MAPE는 원단위, PCC는 불변 ---
        MAE=("mae_z", "mean"), RMSE=("rmse_z", "mean"),
        MAPE=("mape", "mean"),
        # PCC는 Fisher z 변환 후 평균 (상관계수 평균의 표준 절차)
        PCC=("pcc", lambda x: float(np.tanh(np.arctanh(np.clip(x.dropna(), -0.999999, 0.999999)).mean()))
             if x.notna().any() else np.nan),
        PCC_plain=("pcc", "mean"),
        # --- 보조 지표 ---
        MSE_z=("mse_z", "mean"), MAE_orig=("mae", "mean"), RMSE_orig=("rmse", "mean"),
        MASE=("mase", "mean"), sMAPE=("smape", "mean"),
        PIE=("pie", "mean"), PIE_signed=("pie_signed", "mean"),
        PTE=("pte", "mean"),
        PeakWinMAE=("peak_win_mae", "mean"),
        HighMAE=("high_mae", "mean"), HighBias=("high_bias", "mean"),
        AlarmF1=("alarm_f1", "mean"), Lead=("lead_time", "mean"),
        n_cells=("mae", "size"),
    ).reset_index()
    return agg


def main(pred_files=None, tag="all"):
    pred_files = pred_files or sorted(RES.glob("preds_*.csv"))
    dfs = [pd.read_csv(p, parse_dates=["date"]) for p in pred_files]
    preds = pd.concat(dfs, ignore_index=True)
    print(f"예측 {len(preds)} rows / 모델 {preds.model.nunique()}개")
    cm = cell_metrics(preds)
    cm.to_csv(RES / f"cell_metrics_{tag}.csv", index=False)

    s = summarize(cm, by_horizon=False).sort_values("MAE")
    sh = summarize(cm, by_horizon=True)
    s.to_csv(RES / f"summary_{tag}.csv", index=False)
    sh.to_csv(RES / f"summary_by_horizon_{tag}.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n" + "=" * 110)
    print("전체 요약 (호라이즌 h=1..4 평균, 셀=fold×age×horizon)")
    print("=" * 110)
    print(s.round(3).to_string(index=False))
    print("\n" + "=" * 110)
    print("호라이즌별 MAE / MASE / PIE / PTE")
    print("=" * 110)
    piv = sh.pivot(index="model", columns="horizon", values=["MAE", "MASE", "PIE", "PTE"])
    print(piv.round(3).to_string())
    return cm, s


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "all"
    files = [Path(f) for f in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(files, tag)
