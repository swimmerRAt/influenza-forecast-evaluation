"""메인 결과표 생성 + 통계 검정 (설계서 §8, §9)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import cell_metrics, summarize
import metrics as M

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"


def load_all():
    dfs = []
    for p in sorted(RES.glob("preds_*.csv")):
        d = pd.read_csv(p, parse_dates=["date"])
        if "seed" not in d: d["seed"] = 0
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def avg_over_seeds(preds):
    """시드 평균 예측 (셀 내부에서 먼저 평균 — 설계서 §4.3)."""
    return (preds.groupby(["model", "fold", "age_group", "horizon", "target_idx", "date"],
                          as_index=False)
                 .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")))


def main_table(cm):
    s = summarize(cm, by_horizon=False)
    return s.sort_values("MAE")


def dm_tests(preds, target_model, ref_models=None):
    """모델 vs 각 베이스라인 Diebold-Mariano (셀 병합 오차 시퀀스), Holm 보정."""
    ref_models = ref_models or [m for m in preds.model.unique() if m != target_model]
    rows = []
    for h in sorted(preds.horizon.unique()):
        ph = preds[preds.horizon == h]
        tgt = ph[ph.model == target_model].set_index(["fold", "age_group", "target_idx"])
        for rm in ref_models:
            ref = ph[ph.model == rm].set_index(["fold", "age_group", "target_idx"])
            j = tgt[["y_true", "y_pred"]].join(ref[["y_pred"]], rsuffix="_ref", how="inner")
            if len(j) < 20: continue
            e1 = (j.y_pred - j.y_true).values
            e2 = (j.y_pred_ref - j.y_true).values
            dm, p = M.diebold_mariano(e1, e2, h=int(h))
            rows.append(dict(horizon=int(h), ref=rm, n=len(j), dm=dm, p_raw=p,
                             mae=np.mean(np.abs(e1)), mae_ref=np.mean(np.abs(e2))))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = M.holm_bonferroni(t.p_raw.fillna(1.0).values)
        t["win"] = np.where((t.dm < 0) & (t.p_holm < 0.05), "★", "")
    return t


def wilcoxon_cells(cm, target_model, metric="mae"):
    from scipy.stats import wilcoxon
    rows = []
    tgt = cm[cm.model == target_model].set_index(["fold", "age_group", "horizon"])[metric]
    for m in cm.model.unique():
        if m == target_model: continue
        ref = cm[cm.model == m].set_index(["fold", "age_group", "horizon"])[metric]
        j = pd.concat([tgt, ref], axis=1, join="inner").dropna()
        if len(j) < 10: continue
        try:
            st, p = wilcoxon(j.iloc[:, 0], j.iloc[:, 1])
        except Exception:
            st, p = np.nan, np.nan
        rows.append(dict(ref=m, n=len(j), median_diff=float((j.iloc[:, 0] - j.iloc[:, 1]).median()),
                         wins=int((j.iloc[:, 0] < j.iloc[:, 1]).sum()), p_raw=p))
    t = pd.DataFrame(rows)
    if len(t): t["p_holm"] = M.holm_bonferroni(t.p_raw.fillna(1.0).values)
    return t


# ------------------------------------------------------------- 논문용 표 출력
ABL_PAT = r"^(A\d|A\d+[a-z]|A0_|P_|S\d_|T\d_|U\d_)"

def to_markdown(cm, target="peakaware", out=None):
    import io, re
    buf = io.StringIO()
    main = cm[~cm.model.str.match(ABL_PAT)]          # 본 비교 모델
    s = summarize(main, by_horizon=False).sort_values("MAE")
    sh = summarize(main, by_horizon=True)

    def w(x=""): buf.write(x + "\n")

    w("# 실험 결과\n")
    w("셀 = fold(5) × 연령군(6) × 호라이즌(4) = 120. 시드 3개 앙상블.\n")

    w("## Table 2. 전체 예측 정확도\n")
    w("**MAE·RMSE는 z-score 공간**(LTSF 벤치마크 관례). 정규화 분모는 **각 폴드의 학습 구간**에서")
    w("산출해 고정하므로 모델과 무관하며, 모델 간 비교가 성립한다.")
    w("**MAPE는 원단위(%)** — z-score 값은 0을 가로질러 분모가 발산하므로 원단위로만 정의된다.")
    w("**PCC는 선형 변환에 불변**이므로 두 공간에서 값이 같다.\n")
    w("| 모델 | MAE | RMSE | MAPE (%) | PCC |")
    w("|---|---|---|---|---|")
    for _, r in s.sort_values("MAE").iterrows():
        b = "**" if r["model"] == target else ""
        w(f"| {b}{r['model']}{b} | {r.MAE:.4f} | {r.RMSE:.4f} | {r.MAPE:.1f} | {r.PCC:.4f} |")

    w("\n### Table A2. 보조 지표 (원단위 및 스케일 무관)\n")
    w("| 모델 | MAE (원단위) | RMSE (원단위) | MASE | sMAPE (%) |")
    w("|---|---|---|---|---|")
    for _, r in s.sort_values("MAE_orig").iterrows():
        b = "**" if r["model"] == target else ""
        w(f"| {b}{r['model']}{b} | {r.MAE_orig:.2f} | {r.RMSE_orig:.2f} | {r.MASE:.3f} | {r.sMAPE:.1f} |")

    for space, col, fmt in [("MAE (z-score)", "MAE", "{:.4f}"), ("PCC", "PCC", "{:.4f}")]:
        w(f"\n## Table 2b. 호라이즌별 {space}\n")
        p = sh.pivot(index="model", columns="horizon", values=col)
        w("| 모델 | h=1 | h=2 | h=3 | h=4 |"); w("|---|---|---|---|---|")
        for m, r in p.sort_values(1).iterrows():
            b = "**" if m == target else ""
            w(f"| {b}{m}{b} | " + " | ".join(fmt.format(r[h]) for h in [1, 2, 3, 4]) + " |")

    w("\n## Table 3. Peak-aware 지표\n")
    w("PIE는 반드시 PTE와 함께 해석할 것 (궤적을 h주 평행이동하면 PIE≈0이 됨).\n")
    w("| 모델 | PIE | PIE(부호) | PTE(주) | Peak-win MAE | High-ILI MAE | **High-ILI 편향** | 경보 F1 | 선행(주) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in s.sort_values("PeakWinMAE").iterrows():
        b = "**" if r["model"] == target else ""
        w(f"| {b}{r['model']}{b} | {r.PIE:.3f} | {r.PIE_signed:+.3f} | {r.PTE:.2f} | "
          f"{r.PeakWinMAE:.2f} | {r.HighMAE:.2f} | {r.HighBias:+.2f} | {r.AlarmF1:.3f} | {r.Lead:+.2f} |")

    abl = cm[cm.model.str.match(r"^A\d")]
    if len(abl):
        w("\n## Table 4. Ablation (A0_full 대비 Δ, 양수 = 제거 시 악화)\n")
        g = summarize(abl, by_horizon=False).set_index("model")
        if "A0_full" in g.index:
            base = g.loc["A0_full"]
            null = (g.loc["A0_dup", "MAE"] - base.MAE) if "A0_dup" in g.index else float("nan")
            w(f"**중복 대조군 `A0_dup`의 Δ = {null:+.3f}** — 설정이 A0_full과 동일하므로 이 값이 "
              "경험적 노이즈 바닥이다. 이보다 작은 Δ는 해석하지 않는다.\n")
            w("| 구성 | MAE (z) | ΔMAE | 노이즈 배수 | PCC | Peak-win MAE | High-ILI 편향 |")
            w("|---|---|---|---|---|---|---|")
            for m, r in g.sort_values("MAE").iterrows():
                d = r.MAE - base.MAE
                mult = f"{d/null:.1f}×" if null == null and null != 0 else "-"
                w(f"| {m} | {r.MAE:.4f} | {d:+.4f} | {mult} | {r.PCC:.4f} | "
                  f"{r.PeakWinMAE:.2f} | {r.HighBias:+.2f} |")

    txt = buf.getvalue()
    if out: Path(out).write_text(txt)
    return txt


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "peakaware"
    preds = load_all()
    print(f"모델 {preds.model.nunique()}개 / 예측 {len(preds)} rows")
    pa = avg_over_seeds(preds)
    cm = cell_metrics(pa)
    cm.to_csv(RES / "cell_metrics_all.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 60)
    print("\n" + "=" * 120)
    print("Table 2/3  메인 결과 (셀=fold×age×horizon 평균, 원단위 ILI per 1,000)")
    print("=" * 120)
    print(main_table(cm).round(3).to_string(index=False))

    sh = summarize(cm, by_horizon=True)
    print("\n" + "=" * 120); print("호라이즌별 MAE / MASE"); print("=" * 120)
    print(sh.pivot(index="model", columns="horizon", values=["MAE", "MASE"]).round(3).to_string())

    if target in cm.model.values:
        print("\n" + "=" * 120); print(f"Table 6  Diebold-Mariano: {target} vs 베이스라인 (★ = 유의하게 우수)")
        print("=" * 120)
        t = dm_tests(pa, target)
        if len(t): print(t.round(4).to_string(index=False))
        print("\nWilcoxon (셀 단위 MAE):")
        w = wilcoxon_cells(cm, target)
        if len(w): print(w.round(4).to_string(index=False))
        t.to_csv(RES / "dm_tests.csv", index=False)

    md = to_markdown(cm, target, BASE / "docs" / "results.md")
    print(f"\n마크다운 표 저장 → docs/results.md")
