"""코퍼스 확장 · 시드 확대 실험 집계 (docs/protocol_1010_corpus_seeds.md).

stage_a : 설계 A 판정 — **튜닝(val) 시즌만** 읽는다. 한국 4폴드 + 외부 국가 단위, 이항 단측 규칙(§2).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

PROTO = "P1b_realtime"
FOLDS = ["F2", "F3", "F4", "F5"]
ARCHS = ["d3_nocross", "d3_nomulti"]
KEYS = ["fold", "age_group", "horizon", "target_idx"]
SEEDS_A = (0, 1, 2, 3, 4)


def kr_val(design, arch, seeds=SEEDS_A, cond="A_mse"):
    d = pd.read_csv(RES / f"preds_corpus_{PROTO}_{design}_{arch}.csv")
    d = d[(d.split == "val") & (d.condition == cond) & d.seed.isin(seeds)]
    g = d.groupby(KEYS).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                            k=("seed", "nunique")).reset_index()
    assert (g.k == len(seeds)).all(), (design, arch, g.k.value_counts().to_dict())
    return g


def kr_scores(ctx, design):
    sc = {}
    for v in ARCHS:
        g = kr_val(design, v)
        g["z"] = (g.y_pred - g.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(g.fold, g.age_group)]
        sc[v] = g.groupby("fold").z.mean().reindex(FOLDS)
    S = pd.DataFrame(sc)
    return S, S.min(1), S.idxmin(1)


def ext_scores(tag, seeds=SEEDS_A):
    d = pd.read_csv(RES / f"external_corpus_{tag}.csv")
    cx = pd.read_csv(RES / f"external_corpus_{tag}_ctx.csv").set_index("country")
    d = d[(d.split == "val") & d.seed.isin(seeds)]
    g = d.groupby(["country", "horizon", "origin"]).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                                        k=("seed", "nunique")).reset_index()
    g = g[g.k == len(seeds)]
    g["z"] = (g.y_pred - g.y_true).abs() / cx.loc[g.country, "sd_c"].values
    return g.groupby("country").z.mean()


def stage_a():
    ctx = E._fold_ctx()
    Sb, kb, wb = kr_scores(ctx, "base")
    Sa, ka, wa = kr_scores(ctx, "age")
    eb, ea = ext_scores("stageA_base"), ext_scores("stageA_age")
    common = eb.index.intersection(ea.index)
    units = pd.DataFrame({"base": pd.concat([kb, eb[common]]), "age": pd.concat([ka, ea[common]])})
    units["better"] = units.age < units.base
    N = len(units)
    k_need = next(k for k in range(N + 1) if binom.sf(k - 1, N, 0.5) < 0.05)
    n_better = int(units.better.sum())
    kr_ok = bool(ka.mean() <= kb.mean())
    adopt = bool((n_better >= k_need) and kr_ok)
    rep = dict(N=N, k_need=k_need, n_better=n_better, p_sign=float(binom.sf(n_better - 1, N, 0.5)),
               korea_mean_base=round(float(kb.mean()), 4), korea_mean_age=round(float(ka.mean()), 4),
               korea_not_worse=kr_ok, external_mean_base=round(float(eb[common].mean()), 4),
               external_mean_age=round(float(ea[common].mean()), 4),
               korea_better_folds=int((ka < kb).sum()), external_better=int((ea[common] < eb[common]).sum()),
               n_external=int(len(common)), adopt=adopt,
               arch_winner=dict(base=wb.to_dict(), age=wa.to_dict()),
               korea_by_arch=dict(base=Sb.round(4).to_dict(), age=Sa.round(4).to_dict()),
               units=units.round(4).reset_index().rename(columns={"index": "unit"}).to_dict(orient="records"))
    pd.set_option("display.width", 200)
    print(units.round(4).to_string())
    print(json.dumps({k: v for k, v in rep.items() if k != "units"}, indent=1, ensure_ascii=False))
    (RES / "corpus_stageA.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


# ============================================================ 최종 구성 (§3 한국, §4 외부) — 테스트 1회
LOSSES5 = ["A_mse", "asym_mae_L2", "C_pinball75", "weight_hi_L0.4", "asym_mae_L0.4"]
MKEYS = KEYS + ["split"]


def kr_members(design):
    """방법 3 구성원(구조 2 × 손실 5 × 시드 0–9)의 점별 예측. 반환 long DataFrame(member 열 포함)."""
    parts = []
    for v in ARCHS:
        if design == "base":
            fs = [RES / f"preds_losszoo_{PROTO}_s2_{v}{s}.csv" for s in ("", "_b", "_s34a", "_s34b")]
            fs += sorted(RES.glob(f"preds_corpus_{PROTO}_base_{v}_s59*.csv"))   # _s59, _s59b (두 GPU로 나눔)
        else:
            fs = sorted(RES.glob(f"preds_corpus_{PROTO}_age_{v}*.csv"))
        for f in fs:
            d = pd.read_csv(f)
            d = d[d.condition.isin(LOSSES5) & d.split.isin(["val", "cal", "test"])]
            d["arch"] = v
            parts.append(d[MKEYS + ["date", "y_true", "y_pred", "seed", "condition", "arch"]])
    m = pd.concat(parts, ignore_index=True).drop_duplicates(MKEYS + ["arch", "condition", "seed"])
    m["member"] = m.arch + "/" + m.condition + "/s" + m.seed.astype(str)
    return m


def combine(m, how, seeds):
    x = m[m.seed.isin(seeds)]
    g = x.groupby(MKEYS).agg(date=("date", "first"), y_true=("y_true", "first"),
                             y_pred=("y_pred", how), k=("member", "nunique")).reset_index()
    need = len(ARCHS) * len(LOSSES5) * len(seeds)
    assert (g.k == need).all(), (how, len(seeds), g.k.value_counts().to_dict())
    return g.drop(columns="k")


def kr_final(design):
    import eval_1006 as V
    import model_compare as MC
    from stats_infer import holm
    d, ctx, keep, s1 = V.build_common()
    m = kr_members(design)
    m["date"] = pd.to_datetime(m["date"], format="mixed")   # 파일마다 "YYYY-MM-DD" / "YYYY-MM-DD 00:00:00" 혼재
    S10, S5 = tuple(range(10)), tuple(range(5))
    variants = {f"pp_{design}_median100 / final": ("median", S10),
                f"pp_{design}_mean100 / final": ("mean", S10),
                f"pp_{design}_median50 / final": ("median", S5)}
    news = []
    for mid, (how, seeds) in variants.items():
        g = combine(m, how, seeds)
        g = g[g.split.isin(["cal", "test"])]
        te = g[g.split == "test"]
        te = te[pd.MultiIndex.from_frame(te[V.CELL]).isin(keep)]
        g = pd.concat([g[g.split == "cal"], te], ignore_index=True)
        fam, cond = mid.split(" / ")
        g["family"], g["condition"], g["model_id"], g["seed"] = fam, cond, mid, 0
        news.append(g)
    ids = [V.PP_S1, V.RID_S, V.GBM_S, "lightgbm_anchor / baseline"]
    x = pd.concat([d[d.model_id.isin(ids)]] + news, ignore_index=True)
    M = MC.season_metrics(x, ctx)
    mets = ["mae_z", "mae", "rec_mfar", "auc_cell", "pte", "high_bias_z"]
    T = M.groupby("model_id")[mets].mean()
    per = M.pivot(index="model_id", columns="fold", values="mae_z")
    final_id = f"pp_{design}_median100 / final"
    tests = [V.paired(M, final_id, b, "mae_z") for b in ids]
    ph = holm(np.array([t["p"] for t in tests]))
    for t, q in zip(tests, ph):
        t["p_holm4"] = float(q)
    n_te = {k: int(len(g[g.split == "test"])) for k, g in zip(variants, news)}
    rep = dict(design=design, n_test_points=n_te, table=T.round(4).to_dict(orient="index"),
               per_season=per.round(4).to_dict(orient="index"),
               tests=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in tests])
    pd.set_option("display.width", 220)
    print(T.round(4).to_string()); print(per.round(4).to_string())
    print(pd.DataFrame(rep["tests"]).to_string(index=False))
    (RES / f"corpus_final_kr_{design}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    return rep


def ext_metrics(g, cx):
    """external_pa.run_country 와 같은 정의로 국가 · 호라이즌별 지표 (g: 한 국가의 결합 예측, split 포함)."""
    from sklearn.metrics import roc_auc_score
    from external_val import TARGET_FAR
    cal = g[g.split == "cal"]; te = g[g.split == "test"]
    lab_c = (cal.y_true >= cx.alarm_thr).to_numpy(); pc = cal.y_pred.to_numpy()
    lo_m, hi_m = 0.2, 5.0
    for _ in range(40):
        mid = 0.5 * (lo_m + hi_m)
        far = ((pc >= cx.alarm_thr * mid) & ~lab_c).sum() / max((~lab_c).sum(), 1)
        lo_m, hi_m = (mid, hi_m) if far > TARGET_FAR else (lo_m, mid)
    tm = 0.5 * (lo_m + hi_m)
    rows = []
    for h, t in te.groupby("horizon"):
        t = t.sort_values("origin"); yt, yp = t.y_true.to_numpy(), t.y_pred.to_numpy()
        lab = yt >= cx.alarm_thr; hm = yt >= cx.high_thr
        r = dict(horizon=h, mae_z=float(np.mean(np.abs(yp - yt)) / cx.sd_c),
                 high_bias_z=float(np.mean(yp[hm] - yt[hm]) / cx.sd_c) if hm.any() else np.nan,
                 pte=float(abs(np.argmax(yp) - np.argmax(yt))))
        if lab.std() > 0:
            r["auc"] = float(roc_auc_score(lab, yp))
            a = yp >= cx.alarm_thr * tm
            r["rec_mfar"] = int((lab & a).sum()) / max(int(lab.sum()), 1)
        rows.append(r)
    return pd.DataFrame(rows).mean().drop("horizon")


def ext_final(design):
    from scipy import stats as st
    from stats_infer import holm
    tag = f"final_{design}"
    fs = sorted(f for f in RES.glob(f"external_corpus_{tag}_*.csv") if not f.name.endswith("_ctx.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)   # 구조별로 나눈 파일(_nocross, _nomulti)
    d = d.drop_duplicates(["country", "kind", "condition", "seed", "split", "horizon", "origin"])
    cx = (pd.concat([pd.read_csv(str(f)[:-4] + "_ctx.csv") for f in fs])
          .drop_duplicates("country").set_index("country"))
    d["member"] = d.kind + "/" + d.condition + "/s" + d.seed.astype(str)
    need = 2 * len(LOSSES5) * 10
    out = {}
    for how in ("median", "mean"):
        g = d[d.split.isin(["cal", "test"])].groupby(["country", "split", "horizon", "origin"]).agg(
            y_true=("y_true", "first"), y_pred=("y_pred", how), k=("member", "nunique")).reset_index()
        bad = g[g.k != need].country.unique()
        g = g[~g.country.isin(bad)]
        out[how] = pd.DataFrame({c: ext_metrics(gg, cx.loc[c]) for c, gg in g.groupby("country")}).T
        out[how]["excluded"] = len(bad)
    ours = out["median"]
    pa = pd.read_csv(RES / "external_pa_p1b_nocross.csv")
    cur = pa[(pa.model == "peakaware_nocross_pre") & (pa.condition == "A_mse")].groupby("country")[
        ["mae_z", "rec_mfar", "auc", "high_bias_z", "pte"]].mean()
    cl = pd.read_csv(RES / "external_classical_p1b.csv")
    base = {m: cl[cl.model == m].groupby("country")[["mae_z", "rec_mfar", "auc", "high_bias_z", "pte"]].mean()
            for m in ("ridge_anchor_tuned", "lightgbm_anchor_tuned")}
    comps = {"PP 현행(3시드 평균)": cur, **base}
    rows = []
    for name, b in comps.items():
        idx = ours.index.intersection(b.index)
        for met in ("mae_z", "rec_mfar", "auc"):
            diff = (ours.loc[idx, met] - b.loc[idx, met]).dropna()
            p = float(st.ttest_1samp(diff, 0).pvalue) if len(diff) > 2 else np.nan
            better = (diff < 0) if met == "mae_z" else (diff > 0)
            rows.append(dict(comparator=name, metric=met, n=len(diff), ours=float(ours.loc[diff.index, met].mean()),
                             other=float(b.loc[diff.index, met].mean()), delta=float(diff.mean()), p=p,
                             better=f"{int(better.sum())}/{len(diff)}"))
    R = pd.DataFrame(rows)
    fam = R.comparator.isin(["ridge_anchor_tuned", "lightgbm_anchor_tuned"])
    R.loc[fam, "p_holm6"] = holm(R.loc[fam, "p"].fillna(1).values)
    print(pd.DataFrame({k: v.mean() for k, v in {"ours_median": out["median"], "ours_mean": out["mean"], **comps}.items()}).T.round(4).to_string())
    print(R.round(4).to_string(index=False))
    rep = dict(design=design, means={k: v.mean().round(4).to_dict() for k, v in out.items()},
               tests=R.round(4).to_dict(orient="records"), n_country=int(len(ours)))
    (RES / f"corpus_final_ext_{design}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    return rep


if __name__ == "__main__":
    fn = {"stage_a": stage_a, "kr_final": kr_final, "ext_final": ext_final}[sys.argv[1]]
    fn(*sys.argv[2:])
