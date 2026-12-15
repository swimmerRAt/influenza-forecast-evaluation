"""원고 그림 3 — 실제 ILI 곡선과 1–4주 예측 (1012판: 폴드별 주분석 PP-Former·Ridge-AT@strict).

사례 선택 규칙 (결과를 보고 고르지 않도록 고정)
  연령군: 모든 시즌에서 정점이 가장 높은 7–12세 (표 I). 이 군은 Ridge-AT가
          PP-Former보다 평균 오차가 낮은 군이다 — 유리한 사례만 고른 그림이 아니다.
  시즌  : 네 테스트 시즌 전부. 호라이즌: 1–4주 전부.
  모델  : PP-Former, 가장 강한 고전 비교군 Ridge-AT, 가장 강한 딥러닝 비교군 Cola-GNN.
점은 eval_1006.build_common 의 공통 평가점(keep)만. x축은 타깃 주.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S
import rank_p1b as R
import eval_1006 as EV

S.setup()
AGE = "7-12"
# 1012: 폴드별 주분석 모델과 폴드별 튜닝 Ridge-AT (eval_1006.build_common)
MODELS = {EV.PP_S1: "PP-Former", EV.RID_S: "Ridge-AT",
          "colagnn / valsel@ens3": "Cola-GNN"}
SEASON = {"F2": "2022–23", "F3": "2023–24", "F4": "2024–25", "F5": "2025–26"}
CELL = ["fold", "age_group", "horizon", "date"]


def load():
    full, ctx, keep, _ = EV.build_common()          # 테스트 행은 이미 공통 평가점(keep)만
    te = full[full.split == "test"]
    te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
    d = te[te.model_id.isin(MODELS) & (te.age_group == AGE)].copy()
    d["model"] = d.model_id.map(MODELS)
    d["aez"] = R._aez(d, ctx)
    return d, ctx


def weekly(dates, vals):
    """주 간격이 끊긴 곳에 NaN을 넣어 선이 결측 구간을 건너뛰지 않게 한다."""
    x = pd.Series(np.asarray(vals, float), index=pd.DatetimeIndex(dates)).sort_index()
    x = x[~x.index.duplicated()]
    return x.asfreq("7D")


def main():
    d, ctx = load()
    folds = list(SEASON)
    fig, axes = plt.subplots(4, 4, figsize=(S.TEXT_W, 5.6), sharex="col", sharey="col")
    for j, f in enumerate(folds):
        truth = (d[d.fold == f].groupby("date").y_true.first().sort_index())
        hi = ctx[(f, AGE)]["high"]
        pk = truth.idxmax()
        for i, h in enumerate(range(1, 5)):
            ax = axes[i, j]
            ax.axhline(hi, color=S.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
            ax.axvline(pk, color=S.GRID, lw=2.4, zorder=0)
            dh = d[(d.fold == f) & (d.horizon == h)]
            tr = weekly(*zip(*dh.groupby("date").y_true.first().items()))
            ax.plot(tr.index, tr.values, color=S.INK, lw=1.6, zorder=1)
            for m, st in S.MODEL_STYLE.items():
                x = dh[dh.model == m]
                w = weekly(x.date, x.y_pred)
                ax.plot(w.index, w.values, **st)
            ax.grid(axis="y", color=S.GRID, lw=0.5)
            ax.set_axisbelow(True)
            if i == 0:
                sm = d[d.fold == f].groupby("model").aez.mean()
                ax.set_title(f"{SEASON[f]} (fold {f})", fontsize=7.6)
                axes[3, j].text(0.5, -0.30, "sMAE, h = 1–4\n" + "\n".join(
                    f"{m} {sm[m]:.2f}" for m in S.MODEL_STYLE), transform=axes[3, j].transAxes,
                    ha="center", va="top", fontsize=5.8, color=S.INK2, linespacing=1.25)
            if j == 0:
                ax.set_ylabel(f"h = {h} week{'s' if h > 1 else ''}\nILI per 1,000", fontsize=7)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(10, 1, 4, 7) if f != "F5" else (9, 11, 1)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            ax.tick_params(axis="x", labelsize=6.3)
            ax.tick_params(axis="y", labelsize=6.3)
    handles = [Line2D([], [], color=S.INK, lw=1.6, label="Observed ILI")] + \
              [Line2D([], [], color=st["color"], ls=st["ls"], lw=st["lw"], label=m)
               for m, st in S.MODEL_STYLE.items()] + \
              [Line2D([], [], color=S.MUTED, lw=0.6, ls=(0, (2, 2)), label="High-ILI threshold (training 90th pct.)"),
               Line2D([], [], color=S.GRID, lw=2.4, label="Observed peak week")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.005),
               fontsize=6.6, handlelength=2.2, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0.01, 1, 0.965), h_pad=0.5, w_pad=0.6)
    S.save(fig, "fig3_forecast_cases")
    # 캡션·본문용 숫자
    t = d.groupby(["model", "fold"]).aez.mean().unstack()
    print(t.round(3)); print("4시즌 평균:", t.mean(axis=1).round(3).to_dict())
    for f in folds:
        tr = d[d.fold == f].groupby("date").y_true.first()
        pk = tr.idxmax()
        for m in MODELS.values():
            x = d[(d.fold == f) & (d.model == m)]
            pm = x.groupby("horizon").apply(lambda g: (g.loc[g.y_pred.idxmax(), "date"] - pk).days / 7)
            print(f, m, "truth peak", round(tr.max(), 1), pk.date(), "max pred by h",
                  x.groupby("horizon").y_pred.max().round(1).to_dict(), "peak wk err", pm.to_dict())


if __name__ == "__main__":
    main()
