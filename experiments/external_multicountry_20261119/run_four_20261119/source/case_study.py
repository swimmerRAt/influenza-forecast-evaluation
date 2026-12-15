"""스트레스 테스트 (설계서 §7).

7.1 전례 없는 피크에 대한 외삽  — F4(2024-25) 피크는 학습셋 최대치의 1.55배
7.2 상승 국면 한정 평가        — 유행 개시 ~ 피크 도달 구간
7.3 시즌 피크 높이 vs PIE
7.4 연령군별 결과
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FoldData, AGE_GROUPS
from splits import make_folds
from report import load_all, avg_over_seeds
from evaluate import cell_metrics, summarize
import metrics as M

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"


def train_max_table():
    """폴드×연령군의 학습셋 최대 ILI 대비 테스트 피크 비율."""
    rows = []
    for f in make_folds():
        for a in AGE_GROUPS:
            fd = FoldData(f, a, 16)
            tr_max = float(np.nanmax(fd.y_train))
            te_max = float(np.nanmax(fd.y[fd.te_idx]))
            rows.append(dict(fold=f.fold_id, age_group=a, train_max=tr_max,
                             test_peak=te_max, ratio=te_max / tr_max))
    return pd.DataFrame(rows)


def unprecedented_peak(pa, tm, thresh=1.0):
    """테스트 피크가 학습셋 최대치를 초과한 셀에서의 피크 성능."""
    key = tm.set_index(["fold", "age_group"])["ratio"]
    d = pa.copy()
    d["ratio"] = [key.get((f, a), np.nan) for f, a in zip(d.fold, d.age_group)]
    out = []
    for (m, grp), g in d.groupby(["model", d.ratio > thresh]):
        lab = "전례 없는 피크" if grp else "학습 범위 내"
        # 셀별 피크 지표
        recs = []
        for (f, a, h), gg in g.groupby(["fold", "age_group", "horizon"]):
            gg = gg.sort_values("target_idx")
            y, p = gg.y_true.values, gg.y_pred.values
            if len(y) < 5: continue
            recs.append(dict(pie_signed=M.peak_intensity_signed(y, p),
                             pie=M.peak_intensity_error(y, p),
                             pte=M.peak_timing_error(y, p)[0],
                             pw=M.peak_window_mae(y, p),
                             mae=M.mae(y, p)))
        if not recs: continue
        r = pd.DataFrame(recs).mean()
        out.append(dict(model=m, regime=lab, n=len(recs), **r.to_dict()))
    return pd.DataFrame(out)


def ascending_phase(pa):
    """상승 국면(유행 개시 ~ 실제 피크)만으로 제한한 성능."""
    out = []
    for (m, f, a, h), g in pa.groupby(["model", "fold", "age_group", "horizon"]):
        g = g.sort_values("target_idx")
        y, p = g.y_true.values, g.y_pred.values
        if len(y) < 8: continue
        ip = int(np.argmax(y))
        if ip < 4: continue
        y2, p2 = y[:ip + 1], p[:ip + 1]
        out.append(dict(model=m, fold=f, age_group=a, horizon=h,
                        mae=M.mae(y2, p2), bias=float(np.mean(p2 - y2))))
    d = pd.DataFrame(out)
    return d.groupby("model").agg(MAE=("mae", "mean"), Bias=("bias", "mean"),
                                  n=("mae", "size")).sort_values("MAE")


def by_age(cm):
    return (cm.groupby(["model", "age_group"])
              .agg(MAE=("mae", "mean"), PeakWinMAE=("peak_win_mae", "mean"),
                   HighBias=("high_bias", "mean"))
              .reset_index())


def main(target="peakaware"):
    pa = avg_over_seeds(load_all())
    cm = cell_metrics(pa)
    tm = train_max_table()
    pd.set_option("display.width", 200, "display.max_columns", 40)

    print("=" * 100)
    print("§7.1  학습셋 최대치 대비 테스트 피크 비율 (>1.0 = 전례 없는 피크)")
    print("=" * 100)
    print(tm.pivot(index="fold", columns="age_group", values="ratio").round(2).to_string())

    up = unprecedented_peak(pa, tm)
    if len(up):
        print("\n" + "=" * 100)
        print("§7.1  구간별 피크 성능 (pie_signed 음수 = 피크 과소예측)")
        print("=" * 100)
        piv = up.pivot(index="model", columns="regime",
                       values=["pie_signed", "pw", "mae"]).round(3)
        print(piv.to_string())
        up.to_csv(RES / "case_unprecedented_peak.csv", index=False)

    print("\n" + "=" * 100)
    print("§7.2  상승 국면(개시~피크) 한정 성능")
    print("=" * 100)
    asc = ascending_phase(pa)
    print(asc.round(3).to_string())
    asc.to_csv(RES / "case_ascending_phase.csv")

    print("\n" + "=" * 100)
    print("§7.4  연령군별 (제안 모델 + 주요 베이스라인)")
    print("=" * 100)
    ba = by_age(cm)
    keep = [target, "lightgbm_anchor", "sarima", "patchtst_vanilla"]
    ba = ba[ba.model.isin(keep)]
    print(ba.pivot(index="age_group", columns="model",
                   values=["MAE", "HighBias"]).round(2).to_string())
    ba.to_csv(RES / "by_age_group.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "peakaware")
