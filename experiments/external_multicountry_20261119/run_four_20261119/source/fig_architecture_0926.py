"""PP-Former 구조도 (원고 그림 1, 0926판 — 보존용. 1002판은 fig_architecture.py).

규칙
  · 글자는 **전부 상자 안**에 넣는다. 상자 밖 캡션을 쓰면 겹쳐서 못 읽는다.
  · 상자 크기는 글자 폭에 맞춰 고정하고, 글자 수를 상자에 맞춰 줄인다.
  · 구조 제거 실험(VI-D)에서 지지된 요소와 지지되지 않은 요소를 색으로 구분한다.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "figures"
C_OK, C_NO, C_NEU, C_IO = "#cfe3f7", "#f2f2f2", "#e8e8e8", "#ffffff"
EDGE = "#333333"
W, H = 3.9, 0.62
GAP = 0.30


def box(ax, x, y, w, h, lines, face, fs=8.2, style="round,pad=0.02"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style,
                                linewidth=1.0, edgecolor=EDGE, facecolor=face))
    ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=fs,
            linespacing=1.25, zorder=3)
    return y - h / 2


def arrow(ax, x, y0, y1, label=None, dx=0.0):
    ax.add_patch(FancyArrowPatch((x, y0), (x + dx, y1), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=0.9, color=EDGE,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(x + dx + 0.06, (y0 + y1) / 2, label, fontsize=7.2, ha="left",
                va="center", color="#444444")


def main():
    fig, ax = plt.subplots(figsize=(6.6, 11.4))
    ax.axis("off")
    x, y = 3.0, 0.0

    def step(lines, face, h=H, w=W, fs=8.2):
        nonlocal y
        y = box(ax, x, y - h / 2, w, h, lines, face, fs)

    def link(gap=GAP):
        nonlocal y
        arrow(ax, x, y, y - gap)
        y -= gap

    step(["Input   16 weeks x 15 channels",
          "ILI, detection rate, temperature, calendar"], C_IO)
    link()
    step(["Per-age-group standardization",
          "anchor on last observed ILI"], C_NEU)
    link()
    step(["Patching   length 4, stride 1  ->  13 patches"], C_NEU, h=0.44)
    link()
    step(["Multi-scale conv patch embedding  ->  d 64",
          "8 branches, kernels 1 / 3 / 5 / 7",
          "SUPPORTED by the ablation"], C_OK, h=0.84)
    link()
    step(["TokenConvMixer x2   depthwise -> pointwise"], C_NEU, h=0.44)
    link()
    step(["Transformer encoder   3 layers, 4 heads, d 64"], C_NEU, h=0.44)
    link()
    step(["Peak-preserving pooling",
          "attention pooling + top-2 steepest-rise patches",
          "SUPPORTED by the ablation"], C_OK, h=0.84)
    link()
    step(["Context injection   epidemic phase + age embedding"], C_NEU, h=0.44)
    link()
    step(["Dual head   trend  +  alpha x peak residual"], C_NEU, h=0.44)
    link()
    step(["Anchored decoding   add last observed ILI",
          "SUPPORTED by the ablation"], C_OK)
    link()
    step(["Output   ILI at horizons 1 to 4 weeks"], C_IO, h=0.44)

    y -= 0.34
    box(ax, x, y - 0.33, 5.9, 0.66,
        ["SUPPORTED: removing the component worsened the primary endpoint",
         "in at least three of four test seasons (Table 6)"],
        "#ffffff", fs=7.4, style="square,pad=0.03")
    y -= 0.66

    ax.set_xlim(0, 6.0)
    ax.set_ylim(y - 0.12, 0.12)
    fig.tight_layout(pad=0.3)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_ppformer_architecture_0926.{ext}", dpi=300,
                    bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
