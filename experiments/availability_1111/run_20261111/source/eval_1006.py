"""1006판 원고 수정용 추가 집계 (2026-10-09, 외부 검토 의견 대응).

1) 폴드별 재선택(S1)을 주 분석으로 올리기 위한 표 — 지표 전체(MAE·재현율·FAR·AUC·편향·피크 진폭·시점)와
   호라이즌별 sMAE, 피크 지표 쌍대 검정.
2) 폴드별 재선택 모델의 WIS·커버리지 (wis_eval 과 같은 conformal 절차).
3) 구성요소 제거표(d25_ablation)에 피크 진폭·시점·상위꼬리 편향 추가.
4) 목표 FAR 스윕을 본문 표와 같은 집계(시즌별 재현율의 평균)로 다시 — 보충 S4 의 풀링 재현율(0.824)과
   본문 표 III 의 0.786 이 서로 다른 집계였던 것을 맞춘다.
5) 2025–26 단독: 증강판(DevConfig+amp)과 제안 구성을 같은 공통점에서 (보충 S1 의 0.807 정정).

새 학습은 없다. 모든 값은 기존 예측 파일에서 다시 집계한다.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, model_compare as MC, eval_ext as E, strict_eval as S, wis_eval as W, d25_ablation as A
from train import RES

PROTO = "P1b_realtime"
CELL = ["fold", "age_group", "horizon", "date"]
FOLDS = ["F2", "F3", "F4", "F5"]
PP_S1 = "pp_strict_S1 / strict"
POOLED = R.OURS
RID_S, GBM_S = "ridge_anchor_tuned@strict / baseline", "lightgbm_anchor_tuned@strict / baseline"


def build_common():
    ctx = E._fold_ctx()
    out, pick, _ = R.build(PROTO)
    _, wa = S.stage_a("d3", ctx)
    ens = {f: out[out.family == f].condition.str.extract(r"valsel@ens(\d)")[0].dropna().astype(int).max()
           for f in out.family.unique() if f.startswith("peakaware")}
    # 1012: 주분석 = 폴드별 전면 선택(dropout·lookback·구조; docs/protocol_1011_perfold_full.md).
    # 내부 이름 pp_strict_S1 은 그대로 두어 하위 집계가 모두 이 모델을 쓰게 한다. 설계 고정판은 strict_eval 의 S1.
    fw = json.loads((RES / "full_select_stageA.json").read_text())["winner"]
    s1 = {f: f"{fw[f]} / valsel@ens{ens[fw[f]]}" for f in FOLDS}
    pp = S._compose(out, s1, "pp_strict_S1")
    sb = S._strict_baselines()
    full = pd.concat([out, pp, sb], ignore_index=True)
    te0 = out[out.split == "test"]
    keep = R._common_keep(te0[te0.model_id.isin(R._full_season_models(te0))])
    mask = pd.MultiIndex.from_frame(full[CELL]).isin(keep)
    d = full[(full.split != "test") | mask].copy()
    d["seed"] = 0
    return d, ctx, keep, s1


def peak_cells(d, ctx):
    C = E.cell_table(d, ctx)
    C["model_id"] = C.family + " / " + C.condition
    return C.groupby(["model_id", "fold"])[["pie", "pie_signed"]].mean().reset_index()


def paired(M, a, b, met):
    x = M[M.model_id == a].set_index("fold")[met]
    y = M[M.model_id == b].set_index("fold")[met]
    diff = (x - y).dropna()
    p = stats.ttest_1samp(diff, 0).pvalue if diff.std() > 0 else np.nan
    return dict(ours=a, other=b, metric=met, ours_mean=x.mean(), other_mean=y.mean(),
                delta=diff.mean(), p=p, ours_lower=f"{int((diff < 0).sum())}/{len(diff)}")


def far_sweep_season(d, ctx, ids):
    """본문과 같은 규칙: 모델마다 보정 시즌 전체에서 배수 하나 → 시즌별 재현율·FAR → 시즌 평균."""
    rows = []
    for mid in ids:
        g = d[d.model_id == mid]
        cal, te = g[g.split == "cal"], g[g.split == "test"]
        for t in (0.05, 0.10, 0.15, 0.20):
            m = E._fit_thr_mult(cal, ctx, target=t)
            rec, far = [], []
            for f, sub in te.groupby("fold"):
                thr = np.array([ctx[(ff, a)]["alarm"] for ff, a in zip(sub.fold, sub.age_group)])
                r = E._ops(sub.y_true.values >= thr, sub.y_pred.values >= thr * m, "t")
                rec.append(r["rec_t"]); far.append(r["far_t"])
            rows.append(dict(model_id=mid, target_far=t, rec_season_mean=np.mean(rec),
                             far_season_mean=np.mean(far)))
    return pd.DataFrame(rows)


def ablation_peak(ctx, keep):
    rows = {}
    for name, v in A.ROWS + [("cross-variable attention added back", "drop3")]:
        e = A.load(v)
        e = e[pd.MultiIndex.from_frame(e[CELL]).isin(keep)].sort_values(CELL)
        cells = []
        for (f, a, h), g in e.groupby(["fold", "age_group", "horizon"]):
            y, p = g.y_true.values, g.y_pred.values
            c = ctx[(f, a)]
            hi = y >= c["high"]
            cells.append(dict(fold=f, pie=abs(p.max() - y.max()) / max(y.max(), 1e-8),
                              pte=abs(int(np.argmax(p)) - int(np.argmax(y))),
                              hb=np.mean((p - y)[hi]) / c["sd"] if hi.any() else np.nan,
                              ae=np.mean(np.abs(p - y)) / c["sd"]))
        rows[name] = pd.DataFrame(cells).groupby("fold").mean()
    ref = rows["reference"]
    out = []
    for name in rows:
        s = rows[name]
        r = dict(component=name)
        for met in ["pie", "pte", "hb"]:
            r[met] = s[met].mean()
            if name != "reference":
                dd = s[met] - ref[met]
                r[f"d_{met}"] = dd.mean()
                r[f"p_{met}"] = stats.ttest_rel(s[met], ref[met]).pvalue
                worse = (dd > 0) if met != "hb" else (dd < 0)    # 편향은 더 음수일수록 나쁨
                r[f"worse_{met}"] = f"{int(worse.sum())}/4"
        out.append(r)
    return pd.DataFrame(out)


def wis_strict(d, ctx, models):
    dd = d[d.model_id.isin(models)]
    P = W.point_scores(dd, ctx, rule="conf")
    k = P.groupby(CELL).model_id.nunique()
    P = P.set_index(CELL).loc[k[k == len(models)].index].reset_index()
    P.groupby("model_id")[["cov80", "cov95", "wid80_z", "wid95_z"]].mean().to_csv(RES / "eval1006_wis_perfold_pooledcov.csv")
    Sx = P.groupby(["model_id", "fold"])[["wis_z", "wis", "cov80", "cov95", "wid80_z", "wid95_z"]].mean().reset_index()
    T = Sx.groupby("model_id").mean(numeric_only=True)
    tests = W.paired(Sx, PP_S1, "wis_z").set_index("model_id")
    return T.join(tests).sort_values("wis_z"), len(P) // len(models)


def strata_perfold(d, ctx):
    """폴드별 비교군(튜닝 3종은 @strict)으로 호라이즌·연령군별 sMAE와 시즌×연령 셀 승수."""
    te = d[d.split == "test"].copy()
    te["z"] = R._aez(te, ctx)
    orig = sorted(R._common_ids(te[~te.model_id.str.contains("strict")]) - {POOLED})
    swap = {f"{t} / baseline": f"{t}@strict / baseline" for t in S.TUNED}
    ids = [PP_S1] + [swap.get(c, c) for c in orig]
    t = te[te.model_id.isin(ids)]
    H = t.groupby(["model_id", "fold", "horizon"]).z.mean().groupby(["model_id", "horizon"]).mean().unstack()
    A_ = t.groupby(["model_id", "fold", "age_group"]).z.mean().groupby(["model_id", "age_group"]).mean().unstack()
    C = t.groupby(["model_id", "fold", "age_group"]).z.mean().unstack("model_id")
    cells = {c: int((C[PP_S1] < C[c]).sum()) for c in C.columns if c != PP_S1}
    return H, A_, cells


def table4_perfold(M):
    """원고 표 V: 폴드별 재선택 PP-Former 대 사전 지정 23개 비교군(튜닝 3종은 @strict), Holm 23."""
    from statsmodels.stats.multitest import multipletests
    s1 = pd.read_csv(RES / "strict_compare_S1.csv")
    comps = list(s1.comparator) + ["ets / baseline"]
    T = MC.compare(M[M.model_id.isin(comps + [PP_S1])], PP_S1)
    T = T[T.metric == "mae_z"].copy()
    T["p_holm23"] = multipletests(T.p.fillna(1), method="holm")[1]
    return T.sort_values("delta")


def alarm_perfold_multiplier(d, ctx, ids):
    """보충 S4 / 이탈 D8: 경보 배수를 폴드별 보정 시즌에서 따로 맞췄을 때의 재현율·FAR."""
    rows = []
    for mid in ids:
        g = d[d.model_id == mid]
        mp = E._fit_thr_mult(g[g.split == "cal"], ctx)
        rec, far, rp = [], [], []
        for f in FOLDS:
            cal, te = g[(g.split == "cal") & (g.fold == f)], g[(g.split == "test") & (g.fold == f)]
            thr = np.array([ctx[(ff, a)]["alarm"] for ff, a in zip(te.fold, te.age_group)])
            r = E._ops(te.y_true.values >= thr, te.y_pred.values >= thr * E._fit_thr_mult(cal, ctx), "t")
            rec.append(r["rec_t"]); far.append(r["far_t"])
            rp.append(E._ops(te.y_true.values >= thr, te.y_pred.values >= thr * mp, "t")["rec_t"])
        rows.append(dict(model=mid, rec_perfold_mult=np.mean(rec), far_perfold_mult=np.mean(far),
                         rec_pooled_mult=np.mean(rp)))
    return pd.DataFrame(rows)


def extra_perfold(d, ctx, keep):
    """원고 표 IX: 사후 추가 비교군을 폴드별 재선택 PP-Former 와 비교 (추가 4개 안에서만 Holm)."""
    import extra_eval as XE
    from statsmodels.stats.multitest import multipletests
    ex = pd.concat([XE.load_fm(), XE.load_pre(ctx)], ignore_index=True)
    ex = ex[(ex.split != "test") | pd.MultiIndex.from_frame(ex[CELL]).isin(keep)].copy()
    ex["seed"] = 0
    ids = list(XE.FM_MAIN) + list(XE.PRE)
    base = [PP_S1, RID_S, GBM_S, "lstm / valsel@ens5", "dlinear / valsel@ens5"]
    allm = pd.concat([d[d.model_id.isin(base)], ex[ex.model_id.isin(ids)]], ignore_index=True)
    M = MC.season_metrics(allm, ctx).merge(peak_cells(allm, ctx), on=["model_id", "fold"])
    T = M.groupby("model_id")[["mae_z", "rec_mfar", "auc_cell", "pte", "pie"]].mean().sort_values("mae_z")
    Sx = M.set_index(["model_id", "fold"])
    rows = []
    for m in ids + [RID_S, "lstm / valsel@ens5", "dlinear / valsel@ens5"]:
        a, b = Sx.loc[PP_S1].mae_z, Sx.loc[m].mae_z
        diff = a - b
        rows.append(dict(model_id=m, delta=diff.mean(), p=stats.ttest_rel(a, b).pvalue,
                         pp_better=f"{int((diff < 0).sum())}/4"))
    Rt = pd.DataFrame(rows)
    Rt["p_holm4"] = np.nan
    Rt.loc[:len(ids) - 1, "p_holm4"] = multipletests(Rt.p[:len(ids)], method="holm")[1]
    return T, Rt


def main():
    d, ctx, keep, s1 = build_common()
    rep = {"S1_choice": s1, "n_common": len(keep)}
    M = MC.season_metrics(d, ctx)
    Pk = peak_cells(d, ctx)
    M = M.merge(Pk, on=["model_id", "fold"], how="left")
    M.to_csv(RES / "eval1006_season_metrics.csv", index=False)
    T = M.groupby("model_id").mean(numeric_only=True).sort_values("mae_z")
    T.to_csv(RES / "eval1006_table_perfold.csv")

    te = d[d.split == "test"].copy()
    te["z"] = R._aez(te, ctx)
    H = te.groupby(["model_id", "fold", "horizon"]).z.mean().groupby(["model_id", "horizon"]).mean().unstack()
    H.to_csv(RES / "eval1006_by_horizon.csv")

    tests = []
    for a in [PP_S1, POOLED]:
        for b in [RID_S, GBM_S, "ridge_anchor_tuned / baseline", "lightgbm_anchor_tuned / baseline"]:
            for met in ["pie", "pte", "high_bias_z", "abs_high_bias_z", "rec_mfar", "auc_cell"]:
                tests.append(paired(M, a, b, met))
    PT = pd.DataFrame(tests)
    PT.to_csv(RES / "eval1006_peak_tests.csv", index=False)

    FS = far_sweep_season(d, ctx, [PP_S1, POOLED, RID_S, GBM_S, "ridge_anchor_tuned / baseline",
                                   "lightgbm_anchor_tuned / baseline", "colagnn / valsel@ens3"])
    FS.to_csv(RES / "eval1006_far_sweep_season.csv", index=False)

    AB = ablation_peak(ctx, keep)
    AB.to_csv(RES / "eval1006_ablation_peak.csv", index=False)

    WT, nW = wis_strict(d, ctx, [PP_S1, RID_S, GBM_S, "colagnn / valsel@ens3", "lstm / valsel@ens5",
                                 "persistence / baseline"])
    WT.to_csv(RES / "eval1006_wis_perfold.csv")
    rep["wis_points"] = nW

    # 2025–26: 증강판과 제안 구성, 같은 공통점
    f5 = M[M.fold == "F5"].set_index("model_id")
    amp = [m for m in f5.index if m.startswith("peakaware_d3_amp / valsel")]
    rep["F5_amp_vs_proposed"] = {m: round(float(f5.loc[m, "mae_z"]), 4) for m in amp + [POOLED, PP_S1]}
    table4_perfold(M).to_csv(RES / "eval1006_table4_perfold.csv", index=False)
    alarm_perfold_multiplier(d, ctx, [PP_S1, POOLED, RID_S, GBM_S, "lightgbm_anchor / baseline",
                                      "ridge_anchor_tuned / baseline", "colagnn / valsel@ens3",
                                      "lstm / valsel@ens5", "persistence / baseline"]
                             ).to_csv(RES / "eval1006_alarm_perfold_multiplier.csv", index=False)
    XT, XR = extra_perfold(d, ctx, keep)
    XT.to_csv(RES / "eval1006_extra_perfold_table.csv"); XR.to_csv(RES / "eval1006_extra_perfold_tests.csv", index=False)
    Hs, As, cells = strata_perfold(d, ctx)
    Hs.to_csv(RES / "eval1006_by_horizon_perfold.csv"); As.to_csv(RES / "eval1006_by_age_perfold.csv")
    rep["cells_pp_strict_better_of_24"] = cells
    rep["horizon_argmin_perfold"] = Hs.idxmin().to_dict()
    rep["age_argmin_perfold"] = As.idxmin().to_dict()
    (RES / "eval1006_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 60)
    cols = ["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pie", "pte"]
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    print("\n== four-season means (per-fold rows marked @strict / pp_strict_S1)")
    print(T[cols].round(3).to_string())
    print("\n== by horizon"); print(H.loc[[PP_S1, POOLED, RID_S, GBM_S, "ridge_anchor_tuned / baseline"]].round(3).to_string())
    print("\n== peak tests"); print(PT.round(3).to_string(index=False))
    print("\n== FAR sweep (season mean)"); print(FS.round(3).to_string(index=False))
    print("\n== ablation peak"); print(AB.round(3).to_string(index=False))
    print("\n== WIS per-fold"); print(WT.round(3).to_string())


if __name__ == "__main__":
    main()
