"""원고 그림 — 외부 18개 시스템에서 사전학습 전후 비교 (1005판: 경보 지표 2패널, sMAE 패널 제외).
원본 1002판은 fig_external_pretrain.py.

자료·집계는 d25_external_table.py와 같다: 국가별로 시드·호라이즌·시즌 평균 → 국가 단위.
세 지표(sMAE, 경보 판별 AUC, 정합 재현율) × 세 구조(PP-Former, LSTM, DLinear).
각 구조 안에서 왼쪽 = 사전학습 없음, 오른쪽 = 사전학습(평가국 제외). 회색 선이 국가 하나.
Ridge-AT·GBM-AT(자국 자료만)는 가로 기준선. 구조 효과와 사전학습 효과를 나눠 보이는 것이 목적이다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S
from train import RES

S.setup()
ARCH = [("PP-Former", "peakaware_nocross", S.BLUE), ("LSTM", "lstm", S.NEUTRAL),
        ("DLinear", "dlinear", S.NEUTRAL)]
MET = [("auc", "Alarm discrimination, AUC"),
       ("rec_mfar", "Alarm recall at matched FAR")]
YCAP = 2.1                       # sMAE 축 상한 (한 시스템이 3.0 근처)
CLASSIC = [("ridge_anchor_tuned", "Ridge-AT", S.ORANGE, "--"),
           ("lightgbm_anchor_tuned", "GBM-AT", S.ORANGE, ":")]


def load():
    a = pd.read_csv(RES / "external_pa_p1b_all.csv")
    b = pd.read_csv(RES / "external_pa_p1b_nocross.csv")
    c = pd.read_csv(RES / "external_classical_p1b.csv")
    d = pd.concat([a, b, c], ignore_index=True)
    d = d[d.condition.isin(["A_mse", "baseline"]) | d.model.str.contains("anchor")]
    return d.groupby(["model", "country"])[[m for m, _ in MET]].mean()


def main():
    g = load()
    T = g.groupby("model").mean()
    print(T.loc[["peakaware_nocross_pre", "peakaware_nocross", "lstm_pre", "lstm", "dlinear_pre",
                 "dlinear", "ridge_anchor_tuned", "lightgbm_anchor_tuned"]].round(3))
    fig, axes = plt.subplots(1, 2, figsize=(S.TEXT_W * 0.72, 2.35))
    for ax, (k, title) in zip(axes, MET):
        for j, (name, m, col) in enumerate(ARCH):
            x0, x1 = 3 * j, 3 * j + 1
            pre, raw = g.loc[f"{m}_pre"][k], g.loc[m][k]
            idx = pre.dropna().index.intersection(raw.dropna().index)
            for c in idx:
                cap = (lambda v: min(v, YCAP)) if k == "mae_z" else (lambda v: v)
                ax.plot([x0, x1], [cap(raw[c]), cap(pre[c])], color=S.GRID, lw=0.6, zorder=1)
            for xx, ser in ((x0, raw[idx]), (x1, pre[idx])):
                cut = ser > YCAP if k == "mae_z" else ser < -1
                ax.plot([xx] * int((~cut).sum()), ser[~cut], "o", ms=2.2, color=S.MUTED, zorder=2)
                for v in ser[cut]:          # 축 밖 극단값: 위쪽 끝에 ▲와 값
                    ax.plot(xx, YCAP, "^", ms=3.2, color=S.MUTED, zorder=2, clip_on=False)
                    ax.text(xx + 0.18, YCAP, f"{v:.1f}", fontsize=5.2, color=S.INK2,
                            va="center", ha="left")
            ax.plot([x0, x1], [raw[idx].mean(), pre[idx].mean()], color=col, lw=1.8,
                    marker="o", ms=5, mfc=col, mec="white", mew=0.8, zorder=4)
            diff = pre[idx] - raw[idx]
            p = stats.ttest_rel(pre[idx], raw[idx]).pvalue
            better = int(((diff < 0) if k == "mae_z" else (diff > 0)).sum())
            print(name, k, f"no-pre {raw[idx].mean():.3f} pre {pre[idx].mean():.3f}"
                  f" Δ {diff.mean():+.3f} p {p:.3f} better {better}/{len(idx)}")
            ax.text((x0 + x1) / 2, 1.0, f"Δ {diff.mean():+.3f}".replace("-", "−") + f"\n{better}/{len(idx)} improve",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=5.6, color=S.INK2)
        for cm, lab, col, ls in CLASSIC:
            ax.axhline(T.loc[cm, k], color=col, lw=0.9, ls=ls, zorder=3)
        ax.set_xticks([0, 1, 3, 4, 6, 7])
        ax.set_xticklabels(["no", "pre"] * 3, fontsize=6.2)
        for j, (name, _, col) in enumerate(ARCH):
            ax.text(3 * j + 0.5, -0.17, name, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=6.8, fontweight="bold",
                    color=S.BLUE if name == "PP-Former" else S.INK)
        ax.set_xlim(-0.5, 7.5)
        if k == "mae_z":
            ax.set_ylim(0.1, YCAP + 0.08)
        ax.set_title(title, fontsize=7.4, pad=19)
        ax.grid(axis="y", color=S.GRID, lw=0.5); ax.set_axisbelow(True)
    h = [Line2D([], [], color=S.MUTED, marker="o", ms=2.2, lw=0.6, label="one surveillance system"),
         Line2D([], [], color=S.BLUE, marker="o", ms=4.5, lw=1.8, label="PP-Former, mean"),
         Line2D([], [], color=S.NEUTRAL, marker="o", ms=4.5, lw=1.8, label="LSTM / DLinear, mean")] + \
        [Line2D([], [], color=c, ls=ls, lw=0.9, label=f"{lab} (own record only)")
         for _, lab, c, ls in CLASSIC]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=6.3,
               columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.2)
    S.save(fig, "fig6_external_pretraining_1005")


if __name__ == "__main__":
    main()
