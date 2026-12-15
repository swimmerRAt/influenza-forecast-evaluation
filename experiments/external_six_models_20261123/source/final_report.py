"""최종 종합 리포트 — 검토(§experiment_review)에서 지적된 항목을 모두 반영.

포함:
  1. 메인 결과 (MAE/RMSE = z-score, MAPE = 원단위, PCC = Fisher z)  + 표본 가중 민감도
  2. MAPE 분모 하한 민감도
  3. 보고 지연 민감도 (D0~D3)
  4. 튜닝된 베이스라인과의 비교
  5. 파레토 (5 시드)
  6. Ablation (시드 단위 검정 + 중복 대조군 기준)
  7. 폴드별·구간별 분해
"""
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M
from evaluate import cell_metrics, summarize, summarize_weighted
from report import load_all, avg_over_seeds, ABL_PAT
from case_study import train_max_table

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
MAIN = ["peakaware", "lightgbm_anchor", "lightgbm_anchor_tuned", "lightgbm", "lightgbm_tuned",
        "ridge_anchor_tuned", "dlinear", "nlinear", "lstm", "gru", "sarima",
        "persistence", "drift", "hist_avg", "seasonal_naive", "ridge", "ridge_anchor",
        "patchtst_vanilla"]


def load(pattern="preds_*.csv"):
    dfs = []
    for p in sorted(RES.glob(pattern)):
        if "_prefix_leak" in str(p): continue
        d = pd.read_csv(p, parse_dates=["date"])
        if "seed" not in d: d["seed"] = 0
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def sec(title):
    return "\n" + "=" * 108 + f"\n{title}\n" + "=" * 108


def main():
    pd.set_option("display.width", 220, "display.max_columns", 60)
    allp = load()
    pa = avg_over_seeds(allp)
    buf = io.StringIO()

    def w(x=""):
        print(x); buf.write(str(x) + "\n")

    # ---------------- 1. 메인 결과 ----------------
    mp = pa[pa.model.isin(MAIN)]
    cm = cell_metrics(mp)
    s = summarize(cm, False).set_index("model")
    sw = summarize_weighted(cm).set_index("model")
    t = pd.DataFrame({
        "MAE": s.MAE, "RMSE": s.RMSE, "MAPE": s.MAPE,
        "PCC": s.PCC, "PCC_plain": s.PCC_plain,
        "MAE_w": sw.MAE, "PCC_w": sw.PCC, "MAE_orig": s.MAE_orig,
    }).sort_values("MAE")
    w(sec("Table 2. 메인 결과  (MAE·RMSE = z-score / MAPE = 원단위% / PCC = Fisher z 평균)"))
    w("  _w = 표본 가중 집계(민감도), PCC_plain = Fisher 미적용(참고)")
    w(t.round(4).to_string())

    # ---------------- 2. MAPE 하한 민감도 ----------------
    w(sec("Table A3. MAPE 분모 하한 민감도"))
    rows = []
    for fl in [0.5, 1.0, 2.0, 5.0]:
        r = {"floor": fl}
        for m in ["peakaware", "lightgbm_anchor", "lightgbm_anchor_tuned", "sarima"]:
            g = mp[mp.model == m]
            if len(g) == 0: continue
            r[m] = np.mean(np.abs(g.y_pred - g.y_true) / np.maximum(np.abs(g.y_true), fl)) * 100
        rows.append(r)
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    # ---------------- 3. 보고 지연 ----------------
    dly = pa[pa.model.str.match(r"D\d_|persistence_delay1")]
    if len(dly):
        w(sec("Table A4. 보고 지연 민감도 (§2.3) — 'hindcast' 방어"))
        cd = cell_metrics(dly)
        sd = summarize(cd, False).set_index("model")[["MAE", "RMSE", "MAPE", "PCC", "MAE_orig"]]
        base = sd.loc["D0_contemp", "MAE"] if "D0_contemp" in sd.index else np.nan
        sd["Δ vs D0"] = sd.MAE - base
        w(sd.round(4).to_string())

    # ---------------- 4. 파레토 ----------------
    par = pa[pa.model.str.startswith("P_")]
    if len(par):
        w(sec("Table A5 / Fig 5. peak-aware 손실 가중치 파레토"))
        cp = cell_metrics(par)
        sp = summarize(cp, False).set_index("model")
        sp["w"] = [float(m.rsplit("_", 1)[1]) for m in sp.index]
        sp = sp.sort_values("w")
        w(sp[["w", "MAE", "MAE_orig", "PeakWinMAE", "HighBias", "PCC"]].round(4).to_string())
        # 시드 단위 검정: w=0 vs 최적
        ps = par.copy()
        raw = allp[allp.model.str.startswith("P_")]
        if "seed" in raw and raw.seed.nunique() > 1:
            per = raw.assign(ae=(raw.y_pred - raw.y_true).abs()).groupby(["model", "seed"]).ae.mean().unstack()
            if len(per) > 1:
                w("\n  시드별 MAE (원단위):")
                w(per.round(3).to_string())
                z = [m for m in per.index if m.endswith("_0.0")]
                b = per.mean(1).idxmin()
                if z and b != z[0]:
                    d0, db = per.loc[z[0]], per.loc[b]
                    tt, pv = stats.ttest_rel(d0, db)
                    w(f"\n  w=0 ({d0.mean():.3f}) vs 최적 {b} ({db.mean():.3f}): "
                      f"Δ={d0.mean()-db.mean():+.3f}, paired t p={pv:.4f}")

    # ---------------- 5. Ablation (시드 단위) ----------------
    fo = [p for p in RES.glob("preds_ablation_focus_*.csv")]
    if fo:
        w(sec("Table 4. Ablation — 시드 단위 검정 (반복 단위 = 시드)"))
        d = pd.concat([pd.read_csv(p) for p in fo])
        d["ae"] = (d.y_pred - d.y_true).abs()
        ps = d.groupby(["model", "seed"]).ae.mean().unstack()
        if "A0_full" in ps.index:
            a0 = ps.loc["A0_full"]
            null = (ps.loc["A0_dup"] - a0).mean() if "A0_dup" in ps.index else np.nan
            rows = []
            for m in ps.index:
                if m == "A0_full": continue
                diff = ps.loc[m] - a0
                tt, pv = stats.ttest_rel(ps.loc[m], a0)
                rows.append(dict(구성=m, MAE=ps.loc[m].mean(), SD=ps.loc[m].std(ddof=1),
                                 Δ=diff.mean(), 악화시드=int((diff > 0).sum()),
                                 노이즈배수=diff.mean() / null if null == null else np.nan, p=pv))
            tb = pd.DataFrame(rows).sort_values("Δ")
            tb["판정"] = np.where(tb.p < 0.05, "유의", "-")
            w(f"  중복 대조군 A0_dup Δ = {null:+.4f} ← 경험적 노이즈 바닥")
            w(tb.round(4).to_string(index=False))

    # ---------------- 6. 폴드별 / 구간별 ----------------
    w(sec("Table A6. 폴드별 MAE (원단위)"))
    key = [m for m in ["peakaware", "lightgbm_anchor", "lightgbm_anchor_tuned",
                       "sarima", "patchtst_vanilla"] if m in mp.model.unique()]
    fm = (mp[mp.model.isin(key)].assign(ae=lambda x: (x.y_pred - x.y_true).abs())
          .groupby(["model", "fold"]).ae.mean().unstack())
    w(fm.round(2).to_string())

    tm = train_max_table().set_index(["fold", "age_group"])["ratio"]
    mp2 = mp.copy()
    mp2["regime"] = np.where(
        [tm.get((f, a), 0) > 1.0 for f, a in zip(mp2.fold, mp2.age_group)],
        "전례없는피크", "학습범위내")
    w(sec("Table A7. 구간별 MAE (원단위)"))
    rg = (mp2[mp2.model.isin(key)].assign(ae=lambda x: (x.y_pred - x.y_true).abs())
          .groupby(["model", "regime"]).ae.mean().unstack())
    w(rg.round(3).to_string())

    (BASE / "docs" / "final_results.txt").write_text(buf.getvalue())
    print("\n저장 → docs/final_results.txt")


if __name__ == "__main__":
    main()
