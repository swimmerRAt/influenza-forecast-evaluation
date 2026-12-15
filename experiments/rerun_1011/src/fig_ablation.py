"""원고 그림 — 구성요소 제거 실험 (표 VI의 그림판, 1002판).

자료  results/d25_ablation.csv (d25_ablation.py 산출: 기준·제거판 4개, 시즌별 mae_z)
      + 교차변수 어텐션 복원 행 = peakaware_drop3 (A_mse, 시드 0·1·2, 같은 공통점) — 표 VI 마지막 행 0.589
시즌별 차이를 점으로, 네 시즌 평균을 막대로 그린다. 오른쪽 양수 = 바꾸면 나빠짐 = 그 요소가 기여.
어텐션 복원 행은 '제거'가 아니라 '추가'이므로 색과 구획을 달리한다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S
import d25_ablation as A
import rank_p1b as R
from train import RES

S.setup()
FOLDS = ["F2", "F3", "F4", "F5"]
SEASON = {"F2": "2022–23", "F3": "2023–24", "F4": "2024–25", "F5": "2025–26"}
MARK = {"F2": "o", "F3": "s", "F4": "^", "F5": "D"}
LABEL = {"multinational pretraining": "− Pretraining",
         "anchored decoding": "− Anchored decoding",
         "multi-scale patch embedding": "− Multi-scale embedding",
         "peak-preserving pooling": "− Peak-preserving pool."}
PEAK = {"anchored decoding", "peak-preserving pooling"}


def addback_row():
    """교차변수 어텐션 복원 = DevConfig(증강 없음, 드롭아웃 0.3) A_mse 3시드."""
    out, pick, ctx = R.build(A.PROTO)
    te = out[out.split == "test"]
    keep = R._common_keep(te[te.model_id.isin(R._full_season_models(te))])
    e = A.load("drop3")
    e = e[pd.MultiIndex.from_frame(e[A.CELL]).isin(keep)]
    e["ae"] = R._aez(e, ctx)
    return e.groupby("fold").ae.mean()


def main():
    T = pd.read_csv(RES / "d25_ablation.csv").set_index("component_removed")
    ref = T.loc["reference", [f"mae_z_{f}" for f in FOLDS]].values.astype(float)
    rows = []
    for k in ["multinational pretraining", "anchored decoding", "multi-scale patch embedding",
              "peak-preserving pooling"]:
        v = T.loc[k, [f"mae_z_{f}" for f in FOLDS]].values.astype(float)
        rows.append((LABEL[k], v - ref, T.loc[k, "p"], k in PEAK, False))
    ab = addback_row().loc[FOLDS].values
    rows.append(("+ Cross-variable attn.", ab - ref,
                 stats.ttest_rel(ab, ref).pvalue, False, True))

    fig, ax = plt.subplots(figsize=(S.COL_W, 2.3))
    n = len(rows)
    for i, (lab, d, p, peak, added) in enumerate(rows):
        y = n - 1 - i - (0.35 if added else 0)
        col = S.ORANGE if peak else (S.NEUTRAL if added else S.BLUE)
        ax.barh(y, d.mean(), height=0.56, color=col, alpha=0.9 if not added else 0.55,
                edgecolor="none", zorder=2)
        for f, v in zip(FOLDS, d):
            ax.plot(v, y, MARK[f], ms=3.6, mfc="white", mec=S.INK, mew=0.7, zorder=3)
        worse = int((d > 0).sum())
        ax.text(0.262, y, f"+{d.mean():.3f}  {worse}/4  {p:.3f}".replace("0.", ".", 1).replace(" 0.", " ."),
                va="center", ha="left", fontsize=6.2, color=S.INK2)
        print(lab, d.round(4), round(d.mean(), 4), round(p, 3))
    ax.axhline(0.47, color=S.GRID, lw=0.8)
    ax.axvline(0, color=S.INK, lw=0.8)
    ax.set_yticks([n - 1 - i - (0.35 if r[4] else 0) for i, r in enumerate(rows)])
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.set_xlim(-0.03, 0.255)
    ax.text(0.262, n - 0.55, "  Δ     worse   p", fontsize=6.0, fontweight="bold",
            color=S.INK2, va="bottom", ha="left")
    ax.set_xlabel("Δ sMAE vs. PP-Former (positive = change hurts)", fontsize=7)
    ax.grid(axis="x", color=S.GRID, lw=0.5); ax.set_axisbelow(True)
    h = [Line2D([], [], marker=MARK[f], ls="", ms=3.6, mfc="white", mec=S.INK, mew=0.7,
                label=SEASON[f]) for f in FOLDS]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=4, fontsize=6,
              handletextpad=0.2, columnspacing=0.9, borderaxespad=0.1)
    S.save(fig, "fig5_ablation_1002")


if __name__ == "__main__":
    main()
