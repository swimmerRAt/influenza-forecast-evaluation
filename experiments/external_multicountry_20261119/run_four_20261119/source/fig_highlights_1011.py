"""그림 4 (1012판 재실행; 파일명 fig_highlights_1011.py 유지): PP-Former 성능 요약 3패널. 새 계산 없음 — 기존 결과 파일만 읽는다.

(a) 주 지표 sMAE, 선두 모델 + 딥러닝 비교군 (eval1006_table_perfold.csv, ens_ridge_test.json)
(b) 호라이즌별 Ridge-AT 대비 sMAE 감소율 (eval1006_by_horizon_perfold.csv, 폴드별 주분석)
(c) 외부 18개 체계: 사전학습 전후 경보 판별력 AUC (원고 표 VII 값)
"""
import json
import pandas as pd
import figstyle as S
import matplotlib.pyplot as plt

RES = S.BASE / "results"
T = pd.read_csv(RES / "eval1006_table_perfold.csv", index_col=0)["mae_z"]
ENS = json.loads((RES / "ens_ridge_test.json").read_text())["table"]["pp_ridge_ens / strict"]["mae_z"]
H = pd.read_csv(RES / "eval1006_by_horizon_perfold.csv", index_col=0)
H.columns = H.columns.astype(int)

ROWS = [("PP-Former", "pp_strict_S1 / strict"),
        ("GBM, anchored", "lightgbm_anchor / baseline"),
        ("GBM-AT", "lightgbm_anchor_tuned@strict / baseline"),
        ("GBM, tuned", "lightgbm_tuned@strict / baseline"),
        ("Ridge-AT", "ridge_anchor_tuned@strict / baseline"),
        ("Cola-GNN", "colagnn / valsel@ens3"),
        ("Persistence", "persistence / baseline"),
        ("DLinear", "dlinear / valsel@ens5"),
        ("LSTM", "lstm / valsel@ens5")]
EXT = [("PP-Former", 0.850, 0.866), ("LSTM", 0.820, 0.857), ("DLinear", 0.767, 0.824)]   # 표 VII


def main():
    S.setup()
    fig, ax = plt.subplots(1, 3, figsize=(S.TEXT_W, 2.15), gridspec_kw=dict(width_ratios=[1.35, 1, 1], wspace=0.55))

    # (a)
    a = ax[0]
    # 1012: sMAE 오름차순(위가 좋음), 사후 앙상블도 같은 축에서 정렬
    pairs = sorted([("PP-Former + Ridge-AT\n(post hoc)", ENS)] + [(r[0], float(T[r[1]])) for r in ROWS],
                   key=lambda t: t[1])
    labels, vals = [t[0] for t in pairs], [t[1] for t in pairs]
    lo_x = 0.01 * int(min(vals) * 100 - 2)          # 데이터 기반 축 범위
    hi_x = max(vals) + 0.045
    y = list(range(len(vals)))[::-1]
    for yi, lab, v in zip(y, labels, vals):
        ours = lab.startswith("PP-Former")
        col = S.BLUE if ours else S.NEUTRAL
        a.plot([lo_x, v], [yi, yi], color=S.GRID, linewidth=0.6, zorder=1)
        a.plot(v, yi, "o", ms=5.5, mfc=("white" if "post hoc" in lab else col), mec=col, mew=1.1, zorder=3)
        a.text(v + 0.011, yi, f"{v:.3f}", va="center", fontsize=6.6,
               color=S.INK if ours else S.INK2, fontweight="bold" if lab == "PP-Former" else "normal")
    a.set_yticks(y); a.set_yticklabels(labels, fontsize=6.6)
    a.set_xlim(lo_x, hi_x); a.set_xlabel("sMAE (lower is better)")
    a.grid(axis="x", color=S.GRID, linewidth=0.5); a.set_axisbelow(True)
    a.set_title("(a) Primary endpoint, four test seasons", loc="left", fontsize=7.5)

    # (b)
    b = ax[1]
    hs = [1, 2, 3, 4]
    pp, rd = H.loc["pp_strict_S1 / strict"], H.loc["ridge_anchor_tuned@strict / baseline"]
    pp, rd = pp[hs], rd[hs]
    red = (1 - pp / rd) * 100
    b.bar(hs, red.values, width=0.55, color=[S.BLUE if r >= 0 else S.NEUTRAL for r in red.values])
    span = max(red.max(), 0) - min(red.min(), 0)
    for h, r in zip(hs, red.values):
        b.text(h, r + (0.03 * span if r >= 0 else -0.03 * span), f"{r:.1f}%", ha="center",
               va="bottom" if r >= 0 else "top", fontsize=6.6, color=S.INK)
    b.axhline(0, color=S.INK2, linewidth=0.6)
    b.set_xticks(hs); b.set_xlabel("Horizon (weeks)")
    b.set_ylabel("sMAE reduction vs Ridge-AT (%)"); b.set_ylim(min(red.min(), 0) - (0.15 * span if red.min() < 0 else 0), max(red.max(), 0) + 0.18 * span)
    b.grid(axis="y", color=S.GRID, linewidth=0.5); b.set_axisbelow(True)
    b.set_title("(b) PP-Former vs Ridge-AT", loc="left", fontsize=7.5)

    # (c)
    c = ax[2]
    for i, (m, lo, hi) in enumerate(EXT):
        yi = len(EXT) - 1 - i
        col = S.BLUE if m == "PP-Former" else S.NEUTRAL
        c.plot([lo, hi], [yi, yi], color=col, linewidth=1.2, zorder=2)
        c.plot(lo, yi, "o", ms=5, mfc="white", mec=col, mew=1.0, zorder=3)
        c.plot(hi, yi, "o", ms=5, mfc=col, mec=col, zorder=3)
        c.text(hi + 0.006, yi, f"{hi:.3f}", va="center", fontsize=6.6, color=S.INK)
    c.set_yticks(range(len(EXT))); c.set_yticklabels([e[0] for e in EXT][::-1], fontsize=6.6)
    c.set_xlim(0.75, 0.90); c.set_ylim(-0.6, len(EXT) + 0.3)
    c.set_xlabel("Alarm discrimination (AUC)")
    c.grid(axis="x", color=S.GRID, linewidth=0.5); c.set_axisbelow(True)
    c.plot([], [], "o", mfc="white", mec=S.INK2, label="no pretraining")
    c.plot([], [], "o", mfc=S.INK2, mec=S.INK2, label="with pretraining")
    c.legend(loc="upper left", fontsize=6.2, handletextpad=0.2, borderaxespad=0.1)
    c.set_title("(c) External: 18 systems", loc="left", fontsize=7.5)

    S.save(fig, "fig4_highlights_1012")


if __name__ == "__main__":
    main()
