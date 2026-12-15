"""PP-Former 구조도 (원고 그림 1, 1002판).

0926판은 세로 11단 상자열이라 단 폭에 줄이면 글자를 읽을 수 없었다.
1002판은 전체 폭(figure*) U자 흐름으로 바꾸고, 피크를 다루는 두 요소
(peak-preserving pooling, anchored decoding)를 주황으로 강조하며
상자 안에 작동 원리를 작은 도식으로 넣는다.

규칙 (0926판 유지)
  · 글자는 전부 상자 안. 상자 밖 캡션 금지.
  · 제거된 교차변수 어텐션은 그리지 않는다(캡션에서 언급).
  · 사전학습은 모델 전체에 걸리지만, 미세조정 때 고정되는 backbone(임베딩·믹서·인코더)을 괄호로 표시한다.
"""
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import figstyle as S

S.setup()
EDGE = S.INK2


def box(ax, cx, cy, w, h, title, sub, face, edge=EDGE, lw=0.8, title_dy=0.0, fs=7.4):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(cx, cy + h / 2 - 0.09 + title_dy, title, ha="center", va="top",
            fontsize=fs, fontweight="bold", color=S.INK, zorder=3)
    if sub:
        ax.text(cx, cy + h / 2 - 0.27 + title_dy, sub, ha="center", va="top",
                fontsize=6.3, color=S.INK2, linespacing=1.2, zorder=3)


def arrow(ax, p0, p1, color=EDGE, ls="-", lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))


def inset_input(ax, x0, y0, w, h):
    """입력 창: 16주 ILI 곡선과 길이 4 패치 하나."""
    t = np.arange(16)
    y = 0.15 + 0.75 / (1 + np.exp(-(t - 10) / 1.8))
    ax.plot(x0 + t / 15 * w, y0 + y * h, color=S.BLUE, lw=1.0, zorder=4)
    ax.add_patch(Rectangle((x0 + 4 / 15 * w, y0), 3 / 15 * w, h, facecolor="none",
                           edgecolor=S.INK2, lw=0.6, ls="--", zorder=4))


def inset_pool(ax, x0, y0, w, h):
    """13개 패치 토큰의 평균 1차 차분. 가장 가파른 두 패치를 주황으로."""
    rise = np.array([.05, .06, .08, .12, .2, .35, .55, .8, .95, .7, .4, .2, .1])
    top = set(np.argsort(rise)[-2:])
    bw = w / 13
    for i, r in enumerate(rise):
        ax.add_patch(Rectangle((x0 + i * bw + bw * 0.12, y0), bw * 0.76, r * h,
                               facecolor=S.ORANGE if i in top else "#c4cbd3",
                               edgecolor="none", zorder=4))
    ax.plot([x0, x0 + w], [y0, y0], color=S.INK2, lw=0.5, zorder=4)


def inset_anchor(ax, x0, y0, w, h):
    """마지막 관측 ILI(앵커)에 잔차를 더해 1–4주를 낸다."""
    hx = np.arange(5)
    hy = np.array([.18, .26, .33, .42, .5])
    sx = lambda k: x0 + k / 9 * w
    sy = lambda v: y0 + v * h
    ax.plot(sx(hx), sy(hy), color=S.INK2, lw=0.9, marker="o", ms=1.8, zorder=4)
    ax.plot([sx(4), sx(9)], [sy(.5)] * 2, color=S.MUTED, lw=0.7, ls="--", zorder=4)
    fy = np.array([.64, .78, .88, .92])
    for k, v in zip(range(6, 10), fy):
        ax.annotate("", xy=(sx(k), sy(v)), xytext=(sx(k), sy(.5)),
                    arrowprops=dict(arrowstyle="-|>", color=S.ORANGE, lw=0.8,
                                    mutation_scale=5), zorder=5)
        ax.plot(sx(k), sy(v), "o", color=S.ORANGE, ms=2.2, zorder=6)


def main():
    W, H = S.TEXT_W, 2.72
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # ---- 위 줄: 표현 학습 (왼→오) -------------------------------------------
    yt, ht, wt = 2.12, 0.86, 1.22
    xs = [0.70, 2.12, 3.54, 4.96, 6.38]
    box(ax, xs[0], yt, wt, ht, "Input window",
        "16 weeks × 15 channels\nlength-4 patches, stride 1", "#ffffff")
    inset_input(ax, xs[0] - 0.45, yt - 0.40, 0.90, 0.17)
    box(ax, xs[1], yt, wt, ht, "Multi-scale",
        "conv patch embedding\n8 branches, kernel 1–7,\ndilation 1–3, concat", S.BLUE_L)
    box(ax, xs[2], yt, wt, ht, "Token mixing",
        "depthwise → pointwise\nconvolution, residual, ×2\n+ position encoding", S.BLUE_L)
    box(ax, xs[3], yt, wt, ht, "Transformer",
        "encoder\n3 layers, 4 heads,\nwidth 64", S.BLUE_L)
    box(ax, xs[4], yt, wt, ht, "13 patch tokens",
        "one 64-d vector\nper patch", "#ffffff")
    for k in range(13):
        ax.add_patch(Rectangle((xs[4] - 0.52 + k * 0.08, yt - 0.36), 0.065, 0.16,
                               facecolor=S.BLUE_L, edgecolor=S.INK2, lw=0.4, zorder=4))
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + wt / 2, yt), (b - wt / 2, yt))

    # 사전학습 괄호 (임베딩~인코더 초기화)
    xa, xb, yb = xs[1] - wt / 2, xs[3] + wt / 2, yt + ht / 2 + 0.07
    ax.plot([xa, xa, xb, xb], [yb, yb + 0.07, yb + 0.07, yb], color=S.AQUA, lw=1.0)
    ax.text((xa + xb) / 2, yb + 0.11,
            "backbone: pretrained on the multinational corpus (target excluded), frozen for 20 epochs, then fine-tuned at reduced rate",
            ha="center", va="bottom", fontsize=6.5, color="#0f7a55")

    # ---- 아래 줄: 피크 보존 집약과 예측 (오→왼) --------------------------------
    yb_, hb = 0.86, 1.14
    bx = [6.18, 4.42, 2.66, 0.94]
    bw = [1.62, 1.50, 1.50, 1.58]
    box(ax, bx[0], yb_, bw[0], hb, "Peak-preserving pooling",
        "attention pooling\n+ 0.1 × two steepest-rise patches", S.ORANGE_L,
        edge=S.ORANGE, lw=1.4, fs=7.2)
    inset_pool(ax, bx[0] - 0.62, yb_ - 0.52, 1.24, 0.40)
    ax.text(bx[0] - 0.62, yb_ - 0.52 + 0.40, "mean ΔILI per patch", ha="left",
            va="bottom", fontsize=5.6, color=S.INK2)
    box(ax, bx[1], yb_, bw[1], hb, "Context injection",
        "epidemic phase\n(calendar harmonics,\nweeks since last peak)\n+ 8-d age embedding",
        "#ffffff")
    box(ax, bx[2], yb_, bw[2], hb, "Dual head",
        "trend head\n+ α × peak-residual head\n(α learned, init 0.1)\n→ residual vs. anchor",
        "#ffffff")
    box(ax, bx[3], yb_, bw[3], hb, "Anchored decoding",
        "forecast = last observed ILI\n+ predicted residual, h = 1–4", S.ORANGE_L,
        edge=S.ORANGE, lw=1.4, fs=7.2)
    inset_anchor(ax, bx[3] - 0.64, yb_ - 0.53, 1.28, 0.40)

    # 위 → 아래 연결 (오른쪽 끝)
    arrow(ax, (xs[4], yt - ht / 2), (bx[0] + 0.25, yb_ + hb / 2))
    for i in range(3):
        arrow(ax, (bx[i] - bw[i] / 2, yb_), (bx[i + 1] + bw[i + 1] / 2, yb_))
    # 출력
    ax.text(bx[3] - bw[3] / 2, yb_ - hb / 2 - 0.05,
            "Output: ILI 1–4 weeks ahead, per age group", ha="left", va="top",
            fontsize=6.6, fontweight="bold", color=S.INK)

    # 범례
    lx, ly = 3.35, 0.06
    for i, (fc, ec, lab) in enumerate([(S.ORANGE_L, S.ORANGE, "peak-specific component"),
                                       (S.BLUE_L, EDGE, "backbone component")]):
        x = lx + i * 1.75
        ax.add_patch(Rectangle((x, ly), 0.16, 0.10, facecolor=fc, edgecolor=ec,
                               lw=1.0 if i == 0 else 0.8))
        ax.text(x + 0.22, ly + 0.05, lab, va="center", fontsize=6.4, color=S.INK2)
    S.save(fig, "fig1_ppformer_architecture_1002_v1")  # 폐기안. 현행 그림 1은 figures/tikz/fig1_architecture.tex


if __name__ == "__main__":
    main()
