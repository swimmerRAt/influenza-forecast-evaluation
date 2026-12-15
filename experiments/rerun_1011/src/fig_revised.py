"""개정판 그림 — 리뷰 대응 결과를 논문 그림으로.

R1 작동점 정합 재현율 (주 종점) 조건별 비교 + 시즌 단위 95% CI
R2 신뢰도 곡선 (보정) — 예측 초과확률 vs 관측 빈도
R3 준합성 인과 실험 — 조건별 고ILI 편향 (mse vs proposed)
R4 외부 18개국 대응검정 forest plot
R5 기저 편향 → 개선폭 dose-response (KR/EXT/SYN)

색은 CVD 검증을 통과한 고정 순서 팔레트만 사용한다(임의 순환 금지).
기준 조건(A_mse)은 중립 회색으로 두어 '비교 기준'임을 형태로 드러낸다.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
from train import RES, BASE

FIG = BASE / "figures"; FIG.mkdir(exist_ok=True)
# CVD 검증 통과 (light surface #fcfcfb): 모든 인접쌍 ΔE 통과
HUES = ["#2563eb", "#dc2626", "#0d9488", "#b07004", "#7c3aed"]
REFC = "#6b7280"            # 기준 조건 전용 중립색
INK, INK2, GRID = "#1f2328", "#57606a", "#d8dee4"
plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.alpha": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})
REF = "A_mse"


def color_for(cond, order):
    if cond == REF:
        return REFC
    i = [c for c in order if c != REF].index(cond)
    return HUES[i % len(HUES)]


# ------------------------------------------------------------------ R1
def fig_operating_point(proto="P1_realtime"):
    f = RES / f"ext_season_{proto}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    g = d.groupby(["condition", "fold"]).rec_mfar.mean().reset_index()
    s = g.groupby("condition").rec_mfar.agg(["mean", "sem", "count"])
    s = s.sort_values("mean")
    ci = s["sem"] * 1.96
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(s) + 1.4))
    y = np.arange(len(s))
    for i, (name, row) in enumerate(s.iterrows()):
        c = color_for(name, list(s.index))
        ax.plot([row["mean"] - ci.iloc[i], row["mean"] + ci.iloc[i]], [i, i],
                color=c, lw=2, solid_capstyle="round", alpha=.85)
        ax.plot(row["mean"], i, "o", ms=8, color=c, mec="white", mew=1.4, zorder=3)
        ax.text(row["mean"] + ci.iloc[i] + 0.006, i, f"{row['mean']:.3f}",
                va="center", fontsize=8, color=INK2)
    base = s.loc[REF, "mean"] if REF in s.index else None
    if base is not None:
        ax.axvline(base, color=REFC, ls=(0, (4, 3)), lw=1)
    ax.set_yticks(y); ax.set_yticklabels(s.index, fontsize=8.5)
    ax.set_xlabel("Recall at matched operating point (FAR fixed to 0.15 on calibration season)")
    ax.set_title("Primary endpoint — peak-alarm recall after equalizing false-alarm rate", loc="left", pad=10)
    ax.grid(axis="y", visible=False)
    p = FIG / f"R1_operating_point_{proto}.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


# ------------------------------------------------------------------ R2
def fig_reliability(proto="P1_realtime", picks=("A_mse", "proposed_L2", "C_pinball90", "E1_shift")):
    import eval_ext as EX
    from evaluate import _fold_ctx
    files = [RES / f"preds_losszoo_{proto}.csv", RES / f"preds_posthoc_{proto}.csv"]
    files = [f for f in files if f.exists()]
    if not files:
        return None
    d = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)
    ctx = _fold_ctx()
    picks = [c for c in picks if c in set(d.condition)]
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for i, cond in enumerate(picks):
        g = d[d.condition == cond]
        cal, te = g[g.split == "cal"], g[g.split == "test"]
        pool = EX._resid_pool(cal, ctx)
        p = EX._p_exceed(te, ctx, pool)
        thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(te["fold"], te["age_group"])])
        lab = te.y_true.values >= thr
        rc = EX.reliability_curve(p, lab)
        if rc.empty: continue
        c = color_for(cond, [REF] + picks)
        ax.plot(rc.p_mean, rc.obs, "-o", color=c, lw=2, ms=5, mec="white", mew=1)
        ax.annotate(cond, (rc.p_mean.iloc[-1], rc.obs.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=c, va="center")
    ax.set_xlabel("Forecast exceedance probability"); ax.set_ylabel("Observed exceedance frequency")
    ax.set_xlim(-0.02, 1.15); ax.set_ylim(-0.02, 1.02)
    ax.set_title("Calibration — closer to the diagonal is better", loc="left", pad=10)
    p = FIG / f"R2_reliability_{proto}.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


# ------------------------------------------------------------------ R3
def fig_synthetic():
    f = RES / "synthetic_causal.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    piv = d.pivot_table(index="condition", columns="loss", values="high_bias_rel", aggfunc="mean")
    err = d.pivot_table(index="condition", columns="loss", values="high_bias_rel", aggfunc="sem") * 1.96
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(piv)); w = 0.36
    for i, col in enumerate(["mse", "proposed"]):
        c = REFC if col == "mse" else HUES[0]
        ax.bar(x + (i - 0.5) * w, piv[col], w * 0.92, color=c, edgecolor="white", linewidth=1.5,
               label={"mse": "MSE", "proposed": "Proposed loss"}[col])
        ax.errorbar(x + (i - 0.5) * w, piv[col], yerr=err[col], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=0, alpha=.7)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Relative high-ILI bias (negative = under-prediction)")
    ax.set_title("Semi-synthetic control — decomposing the cause of MSE peak under-prediction",
                 loc="left", pad=10)
    ax.legend(loc="lower left", fontsize=8.5)
    p = FIG / "R3_synthetic_causal.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


# ------------------------------------------------------------------ R4
def fig_external_forest():
    f = RES / "external_paired.csv"
    if not f.exists():
        return None
    R = pd.read_csv(f)
    mets = ["rec_mfar", "auc", "high_bias_rel", "mae"]
    R = R[R.metric.isin(mets)]
    conds = sorted(R.condition.unique())
    fig, axes = plt.subplots(1, len(mets), figsize=(3.1 * len(mets), 0.42 * len(conds) + 1.8),
                             sharey=True)
    for j, met in enumerate(mets):
        ax = axes[j]
        sub = R[R.metric == met].set_index("condition").reindex(conds)
        for i, (name, row) in enumerate(sub.iterrows()):
            c = color_for(name, [REF] + conds)
            ax.plot([row.lo, row.hi], [i, i], color=c, lw=2, solid_capstyle="round", alpha=.85)
            ax.plot(row.delta, i, "o", ms=7, color=c, mec="white", mew=1.3, zorder=3)
        ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.set_title(met, fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
        if j == 0:
            ax.set_yticks(range(len(conds))); ax.set_yticklabels(conds, fontsize=8.5)
    # 다중성 보정 전의 원 CI임을 그림 안에 밝힌다 — 보정 후 살아남는 것은 E1_shift의 MAE뿐이다.
    fig.suptitle("External replication, 18 surveillance systems — Δ vs MSE "
                 "(country-level 95% CI, unadjusted; only E1_shift MAE survives Holm)",
                 x=0.01, ha="left", y=0.99)
    p = FIG / "R4_external_forest.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


# ------------------------------------------------------------------ R5
def fig_dose(proto="P1_realtime"):
    import dose_response as DR
    srcs = []
    for name, fn in [("KR", lambda: DR.kr(proto)), ("EXT", DR.ext), ("SYN", DR.syn)]:
        try:
            d, cl = fn()
            if len(d) >= 10: srcs.append((name, d))
        except Exception:
            pass
    if not srcs:
        return None
    fig, axes = plt.subplots(1, len(srcs), figsize=(3.2 * len(srcs), 3.4))
    axes = np.atleast_1d(axes)
    for j, (name, d) in enumerate(srcs):
        ax = axes[j]; c = HUES[j]
        ax.scatter(d.b0, d.abs_gain, s=10, color=c, alpha=.35, edgecolors="none")
        b, a = np.polyfit(d.b0, d.abs_gain, 1)
        xs = np.linspace(d.b0.min(), d.b0.max(), 50)
        ax.plot(xs, a + b * xs, color=c, lw=2)
        ax.axhline(0, color=INK2, lw=1, ls=(0, (4, 3)))
        r = np.corrcoef(d.b0, d.abs_gain)[0, 1]
        ax.set_title(f"{name}  β={b:.3f}, r={r:.2f}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Baseline (MSE) peak bias b0")
        if j == 0: ax.set_ylabel("Reduction in |bias|")
    fig.suptitle("H4 revisited — a continuous relationship, not a threshold", x=0.01, ha="left", y=0.99)
    p = FIG / "R5_dose_response.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def _repel(ax, placed, xy, dx, dy, min_sep=13.0):
    """이미 찍은 라벨과 화면상 거리가 가까우면 세로로 밀어 겹침을 없앤다.
    (조건 이름이 겹쳐 인쇄되면 그림 하나로 신뢰를 잃는다.)"""
    px, py = ax.transData.transform(xy)
    for _ in range(12):
        if all(abs(px + dx - qx) > 46 or abs(py + dy - qy) > min_sep for qx, qy in placed):
            break
        dy += min_sep
    placed.append((px + dx, py + dy))
    return dx, dy


# ------------------------------------------------------------------ R6
def fig_tradeoff(proto="P1_realtime"):
    """정확도(MAE) ↔ 경보 재현율 교환비. 같은 손실 계열을 λ로 이어 경로를 보인다."""
    f = RES / f"ext_seed_{proto}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    g = d.groupby("condition")[["mae", "rec_mfar", "far_mfar"]].mean()
    fams, rest = {}, []
    for c in g.index:
        if "_L" in c and c != REF:
            fams.setdefault(c.rsplit("_L", 1)[0], []).append(c)
        elif c != REF:
            rest.append(c)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    fig.canvas.draw()          # transData 확정 (라벨 겹침 계산에 필요)
    placed = []
    if REF in g.index:
        ax.plot(g.loc[REF, "mae"], g.loc[REF, "rec_mfar"], "o", ms=10, color=REFC,
                mec="white", mew=1.5, zorder=4)
        xy = (g.loc[REF, "mae"], g.loc[REF, "rec_mfar"])
        ax.annotate("MSE (reference)", xy, xytext=_repel(ax, placed, xy, 6, -10),
                    textcoords="offset points", fontsize=8.5, color=REFC)
    for i, (fam, cs) in enumerate(sorted(fams.items())):
        c = HUES[i % len(HUES)]
        pts = g.loc[cs].sort_values("mae")
        xs = [g.loc[REF, "mae"]] + list(pts.mae) if REF in g.index else list(pts.mae)
        ys = [g.loc[REF, "rec_mfar"]] + list(pts.rec_mfar) if REF in g.index else list(pts.rec_mfar)
        ax.plot(xs, ys, "-", color=c, lw=1.6, alpha=.55, zorder=2)
        ax.plot(pts.mae, pts.rec_mfar, "o", ms=7, color=c, mec="white", mew=1.2, zorder=3)
        xy = (pts.mae.iloc[-1], pts.rec_mfar.iloc[-1])
        ax.annotate(fam, xy, xytext=_repel(ax, placed, xy, 5, 3),
                    textcoords="offset points", fontsize=8, color=c)
    for j, c0 in enumerate(rest):
        ax.plot(g.loc[c0, "mae"], g.loc[c0, "rec_mfar"], "s", ms=6.5,
                color=INK2, mec="white", mew=1.2, zorder=3)
        xy = (g.loc[c0, "mae"], g.loc[c0, "rec_mfar"])
        ax.annotate(c0, xy, xytext=_repel(ax, placed, xy, 5, 3),
                    textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlabel("Overall MAE (lower is better)")
    ax.set_ylabel("Recall at matched FAR = 0.15")
    ax.set_title("Accuracy / alarm trade-off at a common operating point", loc="left", pad=10)
    p = FIG / f"R6_tradeoff_{proto}.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


# ------------------------------------------------------------------ R7
def fig_utility(proto="P1_realtime"):
    """비용비(미탐/오탐)에 따른 경보 효용. 어떤 비용 구조에서도 순위가 뒤집히는지 본다."""
    f = RES / f"ext_seed_{proto}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    ratios = [1, 3, 5, 10]
    cols = [f"util{r}_mfar" for r in ratios]
    cols = [c for c in cols if c in d.columns]
    if not cols:
        return None
    g = d.groupby("condition")[cols].mean()
    order = list(g.index)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for cond in order:
        c = color_for(cond, order)
        lw = 2.4 if cond == REF else 1.8
        ax.plot(ratios[:len(cols)], g.loc[cond, cols].values, "-o", color=c, lw=lw,
                ms=5, mec="white", mew=1, alpha=.95 if cond == REF else .8)
    top = g[cols[-1]].sort_values(ascending=False).head(3).index
    for cond in list(top) + ([REF] if REF in g.index else []):
        ax.annotate(cond, (ratios[len(cols) - 1], g.loc[cond, cols[-1]]), xytext=(5, 0),
                    textcoords="offset points", fontsize=8, color=color_for(cond, order),
                    va="center")
    ax.set_xlabel("Cost ratio  C(missed peak) / C(false alarm)")
    ax.set_ylabel("Expected utility per forecast (higher is better)")
    ax.set_xlim(0.7, ratios[len(cols) - 1] * 1.35)
    ax.set_title("Cost-weighted alarm utility at the matched operating point", loc="left", pad=10)
    p = FIG / f"R7_utility_{proto}.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def main(proto="P1_realtime"):
    for fn in (fig_operating_point, fig_reliability, fig_synthetic, fig_external_forest,
               fig_dose, fig_tradeoff, fig_utility):
        try:
            p = fn(proto) if fn.__code__.co_argcount else fn()
        except Exception as e:
            print(f"  (실패) {fn.__name__}: {type(e).__name__}: {e}"); continue
        print(f"  {'저장' if p else '자료없음'} → {p}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1_realtime")
