"""1006판 그림 S1 — 주 종점 쌍대 비교, 폴드별 재선택(주 분석) 기준. 원판은 fig_forest.py.

표 IV와 같은 자료를 그림으로 낸다. 점추정은 전부 제안 모델 쪽이지만 신뢰구간이
대부분 0을 지난다는 사실이 한눈에 보이게 하는 것이 목적이다. 과장 방지용이다.
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
import rank_p1b as R, naming as N
import figstyle as S
S.setup()

OUT = BASE / "figures"
import pandas as pd
OURS = R.OURS


def main():
    # D27: 표 4와 같은 원자료(공정 공통점, d25_tables.py 산출)를 쓴다
    T = pd.read_csv(BASE / "results" / "eval1006_table4_perfold.csv")
    t = T[T.metric == "mae_z"].copy()
    # 표와 같은 표기로 맞춘다
    t["display"] = [N.display(c.split(" / ")[0].replace("@strict", "")).replace("authors' implementation",
                                                        "authors' code") for c in t.comparator]
    # 본문 약어와 통일 (가독성 검토 PASS3)
    ren = {"Ridge (anchored, tuned)": "Ridge-AT", "LightGBM (anchored, tuned)": "GBM-AT",
           "LightGBM (anchored)": "GBM, anchored", "LightGBM (tuned)": "GBM, tuned",
           "LightGBM": "GBM", "Ridge (anchored)": "Ridge, anchored"}
    t["display"] = [ren.get(x, x) for x in t.display]
    t = t.sort_values("delta").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(S.COL_W, 3.9))
    y = range(len(t))
    for i, r in t.iterrows():
        sig = r.p < 0.05
        ax.plot([r.lo, r.hi], [i, i], color=S.INK2, linewidth=0.9, zorder=2)
        ax.plot([r.delta], [i], marker="o", markersize=3.6, zorder=3,
                color=S.BLUE if sig else "white", mec=S.BLUE, mew=0.9)
    ax.axvspan(-0.05, 0.05, color=S.GRID, alpha=0.6, zorder=0, linewidth=0)   # 동등성 여백 ±0.05
    ax.axvline(0, color=S.INK, linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(t.display, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in standardized MAE  (PP-Former minus comparator)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.6)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Negative favors PP-Former. Filled: unadjusted p < 0.05. Band: ±0.05 margin.\n"
                 "Per-fold reselection. None survives Holm correction (23 comparators).",
                 fontsize=6.6, loc="left", pad=4, color=S.INK2)
    fig.tight_layout(pad=0.4)
    S.save(fig, "fig4_primary_forest_1006")


if __name__ == "__main__":
    main()
