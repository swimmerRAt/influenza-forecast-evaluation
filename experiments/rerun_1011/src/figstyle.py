"""원고 그림 공통 스타일 (1002판 그림 1–6).

색은 CVD 검증(dataviz validate_palette.js, light surface)을 통과한 고정 순서만 쓴다.
  모델    PP-Former 파랑 · Ridge-AT 주황 · Cola-GNN 청록 (3색 all-pairs 통과)
  강조    피크 관련 요소(peak-preserving pooling, anchored decoding)는 주황 계열
흑백 인쇄에서도 구분되도록 선 모양·마커를 함께 바꾼다(색 단독 식별 금지).
IEEE 2단 조판 기준: 단 폭 3.5in, 전체 폭 7.16in. 글자는 실제 크기 7–8pt.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "figures"
COL_W, TEXT_W = 3.5, 7.16

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_L, ORANGE_L, AQUA_L = "#d9e8f9", "#fbe0d4", "#d3f0e4"
INK, INK2, MUTED, GRID = "#1f2328", "#57606a", "#8c959f", "#d8dee4"
NEUTRAL, NEUTRAL_L = "#6e7781", "#eef0f2"

MODEL_STYLE = {
    "PP-Former": dict(color=BLUE, ls="-", lw=1.3, zorder=4),
    "Ridge-AT": dict(color=ORANGE, ls="--", lw=1.2, zorder=3),
    "Cola-GNN": dict(color=AQUA, ls=":", lw=1.3, zorder=2),
}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    pad_inches=0.02, facecolor="white")
    print("저장 →", OUT / f"{name}.pdf")
