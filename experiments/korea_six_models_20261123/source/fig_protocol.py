"""원고 그림 2 — 실제 예측 환경을 반영한 평가 절차 (1002판).

(a) 중첩 시즌 롤링 원점 폴드(표 II)를 실제 달력 위에 그린다.
    막대는 패널에서 유효(valid)한 주만 덮는다 — COVID 제외 구간, 2019–20 조기 종료,
    2021–22의 10주, 2025–26의 짧은 시즌이 그대로 보인다.
(b) 예측 원점 t에서 쓸 수 있는 정보: ILI·검출률은 다음 주 소식지에 실리므로 t−1까지,
    기온은 t까지. 타깃은 t+1..t+4 (h=1은 마지막 관측 ILI보다 2주 뒤).
폴드 정의는 splits.make_folds(nested=True)에서 읽는다(손으로 옮기지 않는다).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as S
from splits import make_folds
from dataset import PANEL

S.setup()
ROLE = {"Train": ("#c9ced4", S.INK), "Tuning": (S.BLUE, "white"),
        "Calibration": (S.AQUA, "white"), "Test": (S.ORANGE, "white")}
ROLE_NOTE = {"Tuning": "early stopping, objective selection",
             "Calibration": "alarm thresholds (FAR 0.15), conformal intervals",
             "Test": "not used for fitting or selection in its fold"}


def season_spans():
    p = pd.read_csv(PANEL, parse_dates=["date"])
    q = p[(p.age_group == "7-12") & (p.valid == 1)]
    return {s: (g.date.min(), g.date.max() + pd.Timedelta(days=7)) for s, g in q.groupby("season")}


def panel_a(ax):
    spans = season_spans()
    folds = [f for f in make_folds(nested=True)]
    for i, f in enumerate(folds):
        y = len(folds) - 1 - i
        roles = {s: "Train" for s in f.train_seasons}
        roles.update({f.val_season: "Tuning", f.cal_season: "Calibration", f.test_season: "Test"})
        for s, r in roles.items():
            a, b = spans[s]
            fc, tc = ROLE[r]
            ax.add_patch(Rectangle((mdates.date2num(a), y - 0.32), mdates.date2num(b) - mdates.date2num(a),
                                   0.64, facecolor=fc, edgecolor="white", lw=1.0))
            if r != "Train":
                lab = {"Tuning": "Tune", "Calibration": "Cal"}.get(r, r)
                if (b - a).days >= 250:
                    ax.text(mdates.date2num(a + (b - a) / 2), y, lab, ha="center",
                            va="center", fontsize=6.0, color=tc, fontweight="bold")
                else:                      # 짧은 시즌(2019–20, 2025–26): 막대 옆에 쓴다
                    ax.text(mdates.date2num(b) + 12, y, lab, ha="left", va="center",
                            fontsize=6.0, color=S.INK, fontweight="bold",
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.text(mdates.date2num(pd.Timestamp("2017-07-01")), y, f.fold_id, ha="right",
                va="center", fontsize=7, color=S.INK, fontweight="bold")
    # COVID 제외
    # 1012: 패널 valid==0 구간(2020-03-30 ~ 2022-06-20 주, 끝 = 다음 주 시작)에서 읽는다
    p = pd.read_csv(PANEL, parse_dates=["date"])
    inv = p[(p.age_group == "7-12") & (p.valid == 0) & (p.date >= "2020-01-01")].date
    c0, c1 = inv.min(), inv.max() + pd.Timedelta(days=7)
    ax.axvspan(mdates.date2num(c0), mdates.date2num(c1), facecolor="none", edgecolor=S.MUTED,
               hatch="////", lw=0, alpha=0.6, zorder=0)
    ax.text(mdates.date2num(c0 + (c1 - c0) / 2), 3.62, "COVID-19 period\nexcluded",
            ha="center", va="bottom", fontsize=6.2, color=S.INK2)
    ax.annotate("2021–22: 10 weeks,\ntraining only", xy=(mdates.date2num(pd.Timestamp("2022-07-25")), 3.3),
                xytext=(mdates.date2num(pd.Timestamp("2022-12-01")), 3.78), fontsize=6.0,
                color=S.INK2, va="bottom", arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.6))
    ax.set_ylim(-0.6, 4.35)
    ax.set_xlim(mdates.date2num(pd.Timestamp("2017-05-01")), mdates.date2num(pd.Timestamp("2026-03-15")))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title("(a) Season-level rolling-origin folds", loc="left", fontsize=7.8)
    # 범례 + 역할 설명
    hs = [Rectangle((0, 0), 1, 1, facecolor=ROLE[r][0]) for r in ROLE]
    labs = ["Train"] + [f"{r}: {ROLE_NOTE[r]}" for r in ("Tuning", "Calibration", "Test")]
    ax.legend(hs, labs, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=6.3,
              handlelength=1.1, handleheight=0.9, columnspacing=1.2, labelspacing=0.35)


def panel_b(ax):
    t0 = 0                                     # 예측 원점 t
    weeks = np.arange(-6, 5)
    rows = [("ILI, detection rate", -1, S.BLUE, "published the following week"),
            ("Temperature, calendar", 0, S.AQUA, "same week")]
    for k, (name, last, col, note) in enumerate(rows):
        y = 2 - k
        for w in weeks:
            if w <= t0:
                avail = w <= last
                ax.add_patch(Rectangle((w - 0.42, y - 0.3), 0.84, 0.6,
                                       facecolor=col if avail else "white",
                                       edgecolor=col, lw=0.8, hatch=None if avail else "////"))
        ax.text(-6.75, y, name, ha="right", va="center", fontsize=6.6, color=S.INK)
        ax.text(-6.75, y - 0.36, note, ha="right", va="center", fontsize=5.8, color=S.INK2)
    # 타깃
    for h in range(1, 5):
        ax.add_patch(Rectangle((h - 0.42, -0.3), 0.84, 0.6, facecolor=S.ORANGE_L,
                               edgecolor=S.ORANGE, lw=0.9))
        ax.text(h, 0, f"{h}", ha="center", va="center", fontsize=6.4, color=S.INK)
    ax.text(-6.75, 0, "Forecast targets", ha="right", va="center", fontsize=6.6, color=S.INK)
    ax.text(-6.75, -0.36, "horizon h = 1–4 weeks", ha="right", va="center", fontsize=5.8, color=S.INK2)
    ax.axvline(t0 + 0.5, color=S.INK, lw=0.9, ls="--", zorder=0)
    ax.text(t0 + 0.5, 2.78, "forecast origin t", ha="center", va="bottom", fontsize=6.4,
            color=S.INK, fontweight="bold")
    # h=1까지 2주
    ax.plot([-1, -1], [1.7, -0.5], color=S.BLUE, lw=0.6, ls=":")
    ax.add_patch(FancyArrowPatch((-1, -0.5), (1, -0.5), arrowstyle="<|-|>", mutation_scale=6,
                                 color=S.INK2, lw=0.7))
    ax.text(-1.15, -0.5, "h = 1 is 2 weeks past\nlast published ILI", fontsize=5.6,
            color=S.INK2, ha="right", va="center")
    ax.set_xticks(list(weeks))
    ax.set_xticklabels([("t" if w == 0 else f"{w:+d}").replace("-", "−") for w in weeks], fontsize=6.2)
    ax.set_xlabel("week relative to origin t", fontsize=6.4, labelpad=1)
    ax.set_xlim(-6.6, 4.6); ax.set_ylim(-0.8, 3.1)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title("(b) Information available at the forecast origin", loc="left", fontsize=7.8)
    ax.text(-6.6, -2.05, "Hatched: not yet published at t. Every model, including persistence and SARIMA,\n"
            "sees only published values. Hindcast setting (no delay) is reported as an upper bound.",
            fontsize=5.9, color=S.INK2, va="top", transform=ax.transData)


def main():
    fig = plt.figure(figsize=(S.TEXT_W, 2.55))
    a = fig.add_axes([0.035, 0.36, 0.47, 0.56])
    b = fig.add_axes([0.70, 0.36, 0.30, 0.56])
    panel_a(a); panel_b(b)
    S.save(fig, "fig2_protocol")


if __name__ == "__main__":
    main()
