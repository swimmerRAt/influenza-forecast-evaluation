"""선형 앵커 PP-Former 집계 (2026-10-10, docs/protocol_1010_linanchor.md 규칙).

stage_a : 단계 A — 구조 선택과 앵커 채택 판정 (검증 시즌만)
stage_b : 단계 B — 손실 선택 (검증 시즌만), 폴드별 구성 확정
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

PROTO = "P1b_realtime"
FOLDS = ["F2", "F3", "F4", "F5"]
ARCHS = ["d3_nocross", "d3_nomulti"]
LOSSES = ["A_mse", "asym_mae_L2", "C_pinball75", "weight_hi_L0.4", "asym_mae_L0.4"]
KEYS = ["fold", "age_group", "horizon", "target_idx", "split"]


PREFIX = {"resid": "preds_linanchor", "gate": "preds_lingate", "long": "preds_long"}
MODE = "resid"


def load(variant, mode=None):
    fs = sorted(RES.glob(f"{PREFIX[mode or MODE]}_{PROTO}_{variant}_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(KEYS + ["condition", "seed"])


def ens(d, seeds):
    """시드 평균. 지정 시드가 모두 있는 행만."""
    d = d[d.seed.isin(seeds)]
    agg = dict(date=("date", "first"), y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
               k=("seed", "nunique"))
    if "y_base" in d:
        agg["y_base"] = ("y_base", "first")
    g = d.groupby(KEYS + ["condition"]).agg(**agg).reset_index()
    return g[g.k == len(seeds)].drop(columns="k")


def val_mae_z(e, ctx, col="y_pred"):
    v = e[e.split == "val"].copy()
    sd = np.array([ctx[(f, a)]["sd"] for f, a in zip(v.fold, v.age_group)])
    v["z"] = (v[col] - v.y_true).abs() / sd
    return v.groupby(["condition", "fold"]).z.mean().unstack()


def stage_a():
    ctx = E._fold_ctx()
    old = json.loads((RES / "strict_report.json").read_text())["stageA_d3"]["scores"]
    rows, ridge = {}, None
    for v in ARCHS:
        e = ens(load(v), (0, 1, 2))
        e = e[e.condition == "A_mse"]
        nf = e.groupby("fold").size()
        rows[f"linanchor_{v}"] = val_mae_z(e, ctx).loc["A_mse"]
        if ridge is None and "y_base" in e:
            ridge = val_mae_z(e, ctx, "y_base").loc["A_mse"]
    T = pd.DataFrame(rows).T
    for v in ARCHS:
        T.loc[f"lastanchor_{v}"] = pd.Series({f: old[f][f"peakaware_{v}"] for f in FOLDS})
    if ridge is not None:
        T.loc["ridge_AT (train-fit)"] = ridge
    T = T[FOLDS]
    win_lin = T.loc[[f"linanchor_{v}" for v in ARCHS]].idxmin()
    win_old = T.loc[[f"lastanchor_{v}" for v in ARCHS]].idxmin()
    best_lin = T.loc[[f"linanchor_{v}" for v in ARCHS]].min()
    best_old = T.loc[[f"lastanchor_{v}" for v in ARCHS]].min()
    better = int((best_lin < best_old).sum())
    rep = dict(arch_winner={f: w.replace("linanchor_", "") for f, w in win_lin.items()},
               lin_best=best_lin.round(4).to_dict(), last_best=best_old.round(4).to_dict(),
               folds_lin_better=better, adopt=better >= 3)
    pd.set_option("display.width", 200)
    print(T.round(4).to_string())
    print(json.dumps(rep, indent=1))
    (RES / f"linanchor_stageA{'' if MODE == 'resid' else '_' + MODE}.json").write_text(json.dumps(dict(scores=T.round(5).to_dict(), **rep), indent=1))
    return rep


def stage_b():
    """폴드별 승자 구조에서 손실 5종 × 5시드 앙상블의 검증 sMAE 최소 손실 (기존 valsel@ens5 규칙)."""
    ctx = E._fold_ctx()
    A = json.loads((RES / "linanchor_stageA.json").read_text())
    choice, scores = {}, {}
    for f in FOLDS:
        v = A["arch_winner"][f]
        d = load(v)
        e = ens(d[d.fold == f], (0, 1, 2, 3, 4))
        s = val_mae_z(e, ctx)[f].reindex(LOSSES)
        assert s.notna().all(), (f, v, s)
        choice[f] = dict(arch=v, loss=s.idxmin())
        scores[f] = s.round(4).to_dict()
    rep = dict(choice=choice, val_scores=scores)
    print(json.dumps(rep, indent=1))
    (RES / "linanchor_stageB.json").write_text(json.dumps(rep, indent=1))
    return rep


def compose():
    """확정 구성의 5시드 앙상블 예측 (val·cal·test) → 원래 비교 틀의 행 형식."""
    import rank_p1b as R
    B = json.loads((RES / "linanchor_stageB.json").read_text())["choice"]
    parts = []
    for f, c in B.items():
        d = load(c["arch"])
        e = ens(d[(d.fold == f) & (d.condition == c["loss"])], (0, 1, 2, 3, 4))
        parts.append(e)
    x = pd.concat(parts, ignore_index=True)
    x["date"] = R._dates(x.date)
    x["family"], x["condition"] = "pplin_strict", "strict"
    x["model_id"] = "pplin_strict / strict"
    return x.drop(columns=["y_base"])


def final():
    """규칙 확정 후 한 번만 실행한다 (docs/protocol_1010_linanchor.md §3)."""
    import eval_1006 as V, model_compare as MC, rank_p1b as R
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    d, ctx, keep, s1 = V.build_common()
    x = compose()
    CELL = ["fold", "age_group", "horizon", "date"]
    x = x[(x.split != "test") | pd.MultiIndex.from_frame(x[CELL]).isin(keep)].copy()
    x["seed"] = 0
    nt = (x.split == "test").sum()
    assert nt == len(keep), (nt, len(keep))
    OURS = "pplin_strict / strict"
    full = pd.concat([d, x], ignore_index=True)
    M = MC.season_metrics(full, ctx).merge(V.peak_cells(full, ctx), on=["model_id", "fold"], how="left")
    M.to_csv(RES / "eval1010_season_metrics.csv", index=False)
    T = M.groupby("model_id").mean(numeric_only=True).sort_values("mae_z")
    T.to_csv(RES / "eval1010_table.csv")

    # 사전 지정 23개 비교군 (튜닝 3종은 @strict) — 원고 표 V 와 같은 틀
    s1c = pd.read_csv(RES / "strict_compare_S1.csv")
    comps = list(s1c.comparator) + ["ets / baseline"]
    C = MC.compare(M[M.model_id.isin(comps + [OURS])], OURS)
    C = C[C.metric == "mae_z"].copy()
    C["p_holm23"] = multipletests(C.p.fillna(1), method="holm")[1]
    C.sort_values("delta").to_csv(RES / "eval1010_table4.csv", index=False)

    # 기존 PP-Former(마지막 발표값 앵커)와 직접 비교 + 피크·경보 지표
    PT = pd.DataFrame([V.paired(M, OURS, b, met)
                       for b in [V.PP_S1, V.RID_S, V.GBM_S, "lightgbm_anchor / baseline"]
                       for met in ["mae_z", "mae", "pie", "pte", "high_bias_z", "rec_mfar", "auc_cell"]])
    PT.to_csv(RES / "eval1010_paired.csv", index=False)

    te = full[full.split == "test"].copy()
    te["z"] = R._aez(te, ctx)
    ids = [OURS, V.PP_S1, V.RID_S, V.GBM_S, "lightgbm_anchor / baseline"]
    H = te[te.model_id.isin(ids)].groupby(["model_id", "fold", "horizon"]).z.mean() \
        .groupby(["model_id", "horizon"]).mean().unstack()
    H.to_csv(RES / "eval1010_by_horizon.csv")
    Ag = te[te.model_id.isin(ids)].groupby(["model_id", "fold", "age_group"]).z.mean() \
        .groupby(["model_id", "age_group"]).mean().unstack()
    Ag.to_csv(RES / "eval1010_by_age.csv")
    S = M[M.model_id.isin(ids)].pivot(index="model_id", columns="fold", values="mae_z")
    S.to_csv(RES / "eval1010_season.csv")

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 80)
    cols = ["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pie", "pte"]
    print(T[cols].round(3).head(16).to_string())
    print("\n== vs 23 comparators (Holm 23)")
    print(C.sort_values("delta")[["comparator", "ours", "other", "delta", "lo", "hi", "p", "p_holm23",
                                  "p_tost", "seasons_ours_better"]].round(3).head(12).to_string(index=False))
    print("\n== paired"); print(PT.round(4).to_string(index=False))
    print("\n== season"); print(S.round(3).to_string())
    print("\n== horizon"); print(H.round(3).to_string())
    print("\n== age"); print(Ag.round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 2:
        MODE = sys.argv[2]
    {"a": stage_a, "b": stage_b, "final": final}[sys.argv[1]]()
