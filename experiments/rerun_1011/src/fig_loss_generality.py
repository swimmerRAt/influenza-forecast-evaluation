"""논문 핵심 그림 — 비대칭 peak 가중 손실의 용량-반응 곡선 (모델 무관 범용성).

Fig 1: λ에 따른 (a) 경보 재현율 ↑  (b) 오경보율 ↑ (대가)  (c) High-ILI 편향 ↓  (d) 전체 MAE ↑
       5개 모델 계열을 겹쳐 그려 "아키텍처와 무관하게 같은 방향"임을 보인다.
Fig 2: 파레토 프론티어 — 전체 MAE 손실 대비 경보 재현율 이득 (λ 선택 가이드).
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import cell_metrics

BASE = Path(__file__).resolve().parent.parent
RES, FIG = BASE / "results", BASE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False})

FAM_COLOR = {"dlinear": "#1f77b4", "nlinear": "#17becf", "lstm": "#2ca02c",
             "gru": "#8c564b", "peakaware": "#d62728", "lightgbm": "#ff7f0e"}
FAM_LABEL = {"dlinear": "DLinear (linear)", "nlinear": "NLinear (linear)",
             "lstm": "LSTM (recurrent)", "gru": "GRU (recurrent)",
             "peakaware": "Proposed (Transformer)", "lightgbm": "LightGBM (tree)"}


def collect():
    """모든 계열의 (family, λ, seed) → 지표 표."""
    recs = []

    def add(df, fam, lam):
        for sd, g in df.groupby("seed") if "seed" in df else [(0, df)]:
            c = cell_metrics(g.assign(model=f"{fam}_L{lam}"))
            recs.append(dict(fam=fam, lam=float(lam), seed=sd,
                             rec=c.alarm_rec.mean(), far=c.alarm_far.mean(),
                             f1=c.alarm_f1.mean(), lead=c.lead_time.mean(),
                             bias=c.high_bias.mean(), pw=c.peak_win_mae.mean(),
                             mae=c.mae.mean()))

    # 딥러닝 4계열
    for f in glob.glob(str(RES / "preds_lossgen_*.csv")):
        d = pd.read_csv(f, parse_dates=["date"])
        d["fam"] = d.model.str.rsplit("_L", n=1).str[0]
        d["lam"] = d.model.str.rsplit("_L", n=1).str[1].astype(float)
        for (fam, lam), g in d.groupby(["fam", "lam"]):
            add(g, fam, lam)

    # 제안 모델 (누수 수정본만)
    for f in [str(RES / "preds_pareto_peak_area_weight_fix0.csv"),
              str(RES / "preds_pareto_peak_area_weight_ext0.csv")]:
        if not Path(f).exists(): continue
        d = pd.read_csv(f, parse_dates=["date"])
        d["lam"] = d.model.str.rsplit("_", n=1).str[1].astype(float)
        for lam, g in d.groupby("lam"):
            add(g, "peakaware", lam)

    # LightGBM
    f = RES / "preds_baselines_peakloss.csv"
    if f.exists():
        d = pd.read_csv(f, parse_dates=["date"])
        d["lam"] = d.model.str.extract(r"peak([\d.]+)$")[0].astype(float)
        if "seed" not in d: d["seed"] = 0
        for lam, g in d.groupby("lam"):
            add(g, "lightgbm", lam)
    f = RES / "preds_baselines_tuned.csv"
    if f.exists():
        d = pd.read_csv(f, parse_dates=["date"])
        g = d[d.model == "lightgbm_anchor_tuned"]
        if len(g):
            if "seed" not in g: g = g.assign(seed=0)
            add(g, "lightgbm", 0.0)
    return pd.DataFrame(recs)


def fig_dose_response(r, fname="fig1_dose_response.png"):
    panels = [("rec", "Alarm recall", "higher is better"),
              ("far", "False alarm rate", "increases: the cost of higher recall"),
              ("bias", "High-ILI signed bias", "closer to 0 is better"),
              ("mae", "Overall MAE (original units)", "the cost")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, (col, title, sub) in zip(axes, panels):
        for fam, g in r.groupby("fam"):
            m = g.groupby("lam")[col].mean()
            s = g.groupby("lam")[col].std(ddof=1).fillna(0)
            ax.errorbar(m.index, m.values, yerr=s.values, marker="o", ms=4, lw=1.5,
                        capsize=2, color=FAM_COLOR.get(fam), label=FAM_LABEL.get(fam, fam))
        if col == "bias": ax.axhline(0, color="k", lw=.8, ls=":")
        ax.set_xlabel(r"peak-weight $\lambda$"); ax.set_title(f"{title}\n({sub})", fontsize=8.5)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.suptitle("Asymmetric peak-weighted loss: dose–response across model families", y=1.04)
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


def fig_pareto(r, fname="fig2_pareto_recall_vs_cost.png"):
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for fam, g in r.groupby("fam"):
        m = g.groupby("lam")[["mae", "rec"]].mean().sort_index()
        base = m.iloc[0]
        ax.plot((m.mae - base.mae), (m.rec - base.rec) * 100, "o-", ms=4, lw=1.5,
                color=FAM_COLOR.get(fam), label=FAM_LABEL.get(fam, fam))
        for lam, row in m.iterrows():
            if lam in (0.4, 2.0):
                ax.annotate(f"{lam:g}", (row.mae - base.mae, (row.rec - base.rec) * 100),
                            fontsize=6, textcoords="offset points", xytext=(3, 3))
    ax.axhline(0, color="k", lw=.8); ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel(r"$\Delta$ overall MAE  (cost $\rightarrow$)")
    ax.set_ylabel(r"$\Delta$ alarm recall (%p)  ($\uparrow$ gain)")
    ax.set_title("Cost–benefit of the peak-weighted loss", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)
    return fname


if __name__ == "__main__":
    r = collect()
    r.to_csv(RES / "loss_generality_metrics.csv", index=False)
    print(f"수집: {len(r)}행, 계열 {sorted(r.fam.unique())}, λ {sorted(r.lam.unique())}")
    print("생성:", fig_dose_response(r), fig_pareto(r))
