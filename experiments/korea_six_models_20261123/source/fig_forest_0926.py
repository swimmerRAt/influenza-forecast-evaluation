"""원고 그림 2 — 주 종점 쌍대 비교 포레스트 플롯.

표 IV와 같은 자료를 그림으로 낸다. 점추정은 전부 제안 모델 쪽이지만 신뢰구간이
대부분 0을 지난다는 사실이 한눈에 보이게 하는 것이 목적이다. 과장 방지용이다.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
import rank_p1b as R, naming as N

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

    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    y = range(len(t))
    for i, r in t.iterrows():
        sig = r.p < 0.05
        ax.plot([r.lo, r.hi], [i, i], color="#444444", linewidth=1.1, zorder=2)
        ax.plot([r.delta], [i], marker="o", markersize=5, zorder=3,
                color="#1f6fb4" if sig else "#999999")
    ax.axvline(0, color="#aa2222", linewidth=1.0, linestyle="--", zorder=1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(t.display, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in standardized MAE  (PP-Former minus comparator)", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Negative favors PP-Former.  Filled marks: unadjusted p < 0.05.\n"
                 "No comparison survives Holm correction over 23 comparators.",
                 fontsize=8.6, loc="left", pad=8)
    fig.tight_layout(pad=0.4)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_primary_forest_0926.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")
    print("저장 →", OUT / "fig2_primary_forest_0926.png")


if __name__ == "__main__":
    main()
