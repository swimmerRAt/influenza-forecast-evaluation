"""논문 그림 생성 (설계서 §9)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import cell_metrics
from report import load_all, avg_over_seeds

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"; FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})
C = {"model": "#c0392b", "sarima": "#2980b9", "lightgbm": "#27ae60",
     "persistence": "#7f8c8d", "patchtst_vanilla": "#8e44ad", "dlinear": "#e67e22"}


def fig_trajectories(pa, target, refs, h=2, fname="fig2_trajectories.png"):
    """Fig 2: 시즌별 실측 vs 예측 (연령군 19-49)."""
    d = pa[(pa.horizon == h) & (pa.age_group == "19-49")]
    folds = sorted(d.fold.unique())
    fig, axes = plt.subplots(len(folds), 1, figsize=(8, 2.0 * len(folds)), sharex=False)
    if len(folds) == 1: axes = [axes]
    for ax, f in zip(axes, folds):
        g = d[d.fold == f].sort_values("target_idx")
        t = g[g.model == target]
        ax.plot(t.date, t.y_true, "k-", lw=1.8, label="Observed")
        ax.plot(t.date, t.y_pred, "-", color=C["model"], lw=1.6, label=target)
        for r in refs:
            gr = g[g.model == r]
            if len(gr): ax.plot(gr.date, gr.y_pred, "--", lw=1.1, alpha=.8,
                                color=C.get(r, "gray"), label=r)
        ax.set_title(f"{f}  (test season)", fontsize=9, loc="left")
        ax.set_ylabel("ILI")
    axes[0].legend(ncol=4, fontsize=7, frameon=False)
    fig.suptitle(f"Observed vs forecast (h={h} weeks, age 19-49)", y=.995)
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


def fig_horizon_skill(cm, models, fname="fig4_horizon_skill.png"):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, (met, lab) in zip(axes, [("mae", "MAE"), ("mase", "MASE"), ("high_mae", "High-ILI MAE")]):
        for m in models:
            g = cm[cm.model == m].groupby("horizon")[met].mean()
            ax.plot(g.index, g.values, "o-", ms=4, label=m, color=C.get(m))
        ax.set_xlabel("horizon (weeks)"); ax.set_ylabel(lab); ax.set_xticks([1, 2, 3, 4])
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


def fig_peak_bias(cm, models, fname="fig7_peak_bias.png"):
    """Fig 7: 피크 구간 편향 — 논문의 핵심 주장."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    g = cm[cm.model.isin(models)].groupby("model")
    order = g["high_bias"].mean().sort_values().index.tolist()
    vals = [cm[cm.model == m]["high_bias"].dropna() for m in order]
    axes[0].boxplot(vals, labels=order, vert=False, widths=.6, showfliers=False)
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_xlabel("High-ILI signed bias  (negative = under-prediction)")
    for m in models:
        s = cm[cm.model == m]
        axes[1].scatter(s["pte"], s["pie"], s=18, alpha=.65, label=m, color=C.get(m))
    axes[1].set_xlabel("Peak timing error (weeks)"); axes[1].set_ylabel("Peak intensity error")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


def fig_ablation(cm_abl, base="A0_full", fname="fig6_ablation.png"):
    g = cm_abl.groupby("model").agg(mae=("mae", "mean"), hb=("high_bias", "mean"),
                                    pw=("peak_win_mae", "mean"))
    if base not in g.index: return None
    d = (g - g.loc[base]).drop(index=base).sort_values("mae")
    fig, ax = plt.subplots(figsize=(7, .28 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.barh(y - .2, d.mae, height=.38, label="$\\Delta$ overall MAE", color="#34495e")
    ax.barh(y + .2, d.pw, height=.38, label="$\\Delta$ peak-window MAE", color="#c0392b")
    ax.set_yticks(y); ax.set_yticklabels(d.index, fontsize=7)
    ax.axvline(0, color="k", lw=1); ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("Change vs A0_full  (positive = removal hurts = component contributes)")
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


def fig_pareto(cm_p, fname="fig5_pareto.png"):
    """Fig 5: 전체 MAE ↔ 피크 정확도 교환비."""
    import re
    g = cm_p.groupby("model").agg(mae=("mae","mean"), pw=("peak_win_mae","mean"),
                                  hb=("high_bias","mean"), pie=("pie_signed","mean"))
    g["w"] = [float(re.search(r"_([\d.]+)$", m).group(1)) if re.search(r"_([\d.]+)$", m) else np.nan
              for m in g.index]
    g = g.dropna(subset=["w"]).sort_values("w")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(g.mae, g.pw, "o-", color=C["model"])
    for _, r in g.iterrows():
        axes[0].annotate(f"{r.w:g}", (r.mae, r.pw), fontsize=7,
                         textcoords="offset points", xytext=(4, 4))
    axes[0].set_xlabel("Overall MAE"); axes[0].set_ylabel("Peak-window MAE")
    axes[0].set_title("Accuracy / peak trade-off", fontsize=9)
    axes[1].plot(g.w, g.hb, "o-", label="High-ILI bias", color="#c0392b")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xlabel("peak-aware loss weight"); axes[1].set_ylabel("High-ILI signed bias")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


def main(target="peakaware"):
    preds = load_all(); pa = avg_over_seeds(preds)
    cm = cell_metrics(pa)
    main_models = [m for m in [target, "sarima", "lightgbm", "patchtst_vanilla",
                               "dlinear", "persistence"] if m in cm.model.values]
    made = []
    made.append(fig_trajectories(pa, target, [m for m in main_models if m != target][:3]))
    made.append(fig_horizon_skill(cm, main_models))
    made.append(fig_peak_bias(cm, main_models))
    par = cm[cm.model.str.startswith("P_")]
    if len(par): made.append(fig_pareto(par))
    abl = cm[cm.model.str.match(r"A\d")] if cm.model.str.match(r"A\d").any() else None
    if abl is not None and len(abl):
        made.append(fig_ablation(abl))
    print("생성:", [m for m in made if m])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "peakaware")
