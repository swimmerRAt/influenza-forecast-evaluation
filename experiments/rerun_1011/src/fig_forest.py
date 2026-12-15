"""원고 그림 4 — 주 종점 쌍대 비교 포레스트 플롯 (1002판: 단 폭 실측 크기, 공통 스타일. 0926판은 fig_forest_0926.py).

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
    T = pd.read_csv(BASE / "results" / "d25_table4.csv")
    t = T[T.metric == "mae_z"].copy()
    # 표와 같은 표기로 맞춘다
    t["display"] = [N.display(c.split(" / ")[0]).replace("authors' implementation",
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
    ax.axvline(0, color=S.INK, linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(t.display, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in standardized MAE  (PP-Former minus comparator)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.6)
    ax.grid(axis="x", color=S.GRID, linewidth=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Negative favors PP-Former. Filled: unadjusted p < 0.05.\n"
                 "None survives Holm correction over 23 comparators.",
                 fontsize=6.6, loc="left", pad=4, color=S.INK2)
    fig.tight_layout(pad=0.4)
    S.save(fig, "fig4_primary_forest_1002")


if __name__ == "__main__":
    main()
