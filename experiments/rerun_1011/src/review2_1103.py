"""JAEHONG 2차 심사 대응 분석 (2026-11-03).

M3  보정 자료 중복 사용: 점예측 배율 k를 튜닝 시즌(val)에서 고르고, conformal 잔차는 보정 시즌(cal)만 쓰는 분리판과
    기존판(k와 잔차 모두 cal)을 비교. 순위 ⌈(n+1)(1−α)⌉ > n 이어서 최대 잔차로 잘리는 셀의 비율도 센다.
M4  WIS 차이의 시즌 대응 95% 구간, 최종 PP 구간의 시즌·연령·호라이즌별 coverage.
M6  별도 경보 앙상블 vs 점예측 앙상블 경보: 시즌별 차이, (시즌×연령) 군집 부트스트랩 구간, network 수.
M7  onset: 독립 단위는 (시즌×연령) 28개. 호라이즌별 요약과 군집 부트스트랩, 매우 이른(≥6주)·늦은(<0) 경보 비율,
    사건 기저율 대비 PPV.
출력: results/review2_1103_*.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import eval_1006 as V, eval_ext as E, rank_p1b as R, wis_eval as W
import final_interval_1103 as FI
import final_alarm_perfold_1102 as FA
from alarm_foldlocal_1103 import PP_POINT, PP_ALARM
from train import RES

G = np.round(np.arange(0.80, 1.41, 0.02), 2)
CELL = ["fold", "age_group", "horizon", "date"]
FOLDS = ("F2", "F3", "F4", "F5")
rng = np.random.default_rng(0)


def e4_point():
    dl = R._load_dl("P1b_realtime")
    x = dl[dl.family.isin([f"peakaware_cj_A{i}" for i in (1, 2, 3, 4)]) & (dl.condition == "C_pinball75")]
    e = R._ensemble(x)
    for c in ("fold", "age_group", "split"): e[c] = e[c].astype(str)
    f = e.groupby(["fold", "age_group", "horizon", "date", "split"], as_index=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    f["date"] = pd.to_datetime(f.date)
    return f


def pick_k(f, split, ctx):
    g = f[f.split == split].copy(); g["sd"] = [ctx[(a, b)]["sd"] for a, b in zip(g.fold, g.age_group)]
    sm = lambda x, k: (np.abs(k * x.y_pred - x.y_true) / x.sd).groupby(x.age_group).mean().mean()
    return {(fo, h): float(G[np.argmin([sm(g[(g.fold == fo) & (g.horizon == h)], k) for k in G])])
            for fo in FOLDS for h in (1, 2, 3, 4)}


def m3(ctx, keep):
    f = e4_point(); out, trunc = [], []
    for name, split in (("k on calibration season (paper)", "cal"), ("k on tuning season (separated)", "val")):
        k = pick_k(f, split, ctx)
        g = f[f.split.isin(["cal", "test"])].copy()
        g["y_pred"] = g.y_pred * [k[(a, h)] for a, h in zip(g.fold, g.horizon)]
        g["model_id"] = name
        g = g[(g.split == "cal") | pd.MultiIndex.from_frame(g[CELL]).isin(keep)]
        P = FI.intervals(g, ctx, "cell")
        te = g[g.split == "test"]
        sm = te.assign(ae=(te.y_pred - te.y_true).abs() / [ctx[(a, b)]["sd"] for a, b in zip(te.fold, te.age_group)]) \
               .groupby(["fold", "age_group", "horizon"]).ae.mean().groupby("fold").mean()
        S = P.groupby("fold")[["wis_z", "cov50", "cov80", "cov95"]].mean()
        out.append(dict(variant=name, sMAE=sm.mean(), **S.mean().to_dict(),
                        **{f"cov80_{fo}": S.loc[fo, "cov80"] for fo in FOLDS},
                        **{f"cov95_{fo}": S.loc[fo, "cov95"] for fo in FOLDS},
                        k=json.dumps({f"{a}|{h}": v for (a, h), v in k.items()})))
    cal = f[f.split == "cal"]
    n = cal.groupby(["fold", "age_group", "horizon"]).size()
    for lv in W.LEVELS:
        a = 1 - lv
        trunc.append(dict(level=lv, cells=len(n), cells_truncated=int((np.ceil((n + 1) * (1 - a)) > n).sum()),
                          n_min=int(n.min()), n_median=float(n.median())))
    pd.DataFrame(out).to_csv(RES / "review2_1103_m3_conformal_split.csv", index=False)
    pd.DataFrame(trunc).to_csv(RES / "review2_1103_m3_truncation.csv", index=False)
    print(pd.DataFrame(out).drop(columns="k").round(3).to_string(index=False))
    print(pd.DataFrame(trunc).to_string(index=False))


def m4():
    P = pd.read_csv(RES / "final_interval_1103_points.csv")
    P = P[P.rule == "cell"]
    S = P.groupby(["model_id", "fold"]).wis_z.mean().unstack()
    rows = []
    for m in S.index:
        if m == PP_POINT: continue
        d = (S.loc[PP_POINT] - S.loc[m]).dropna(); nn = len(d)
        ci = stats.t.interval(0.95, nn - 1, d.mean(), d.std(ddof=1) / np.sqrt(nn))
        rows.append(dict(comparator=m, d_wis_z=d.mean(), lo=ci[0], hi=ci[1], p=stats.ttest_1samp(d, 0).pvalue,
                         seasons_pp_better=f"{int((d < 0).sum())}/{nn}"))
    T = pd.DataFrame(rows).sort_values("d_wis_z"); T.to_csv(RES / "review2_1103_m4_wis_diff.csv", index=False)
    pp = P[P.model_id == PP_POINT]
    cov = pd.concat([pp.groupby("fold")[["cov80", "cov95"]].mean().assign(stratum="season"),
                     pp.groupby("age_group")[["cov80", "cov95"]].mean().assign(stratum="age"),
                     pp.groupby("horizon")[["cov80", "cov95"]].mean().assign(stratum="horizon")])
    cov.to_csv(RES / "review2_1103_m4_coverage_strata.csv")
    print(T.round(3).to_string(index=False)); print(cov.round(3).to_string())


def m6(ctx, keep):
    S = pd.read_csv(RES / "alarm_foldlocal_1103_season.csv")
    S = S[(S.rule == "fold-local") & S.model_id.isin([PP_ALARM, PP_POINT])].pivot(index="fold", columns="model_id",
                                                                                     values=["recall", "far", "ppv"])
    # 군집 부트스트랩: (시즌×연령) 단위로 test 점을 재표집, 각 모델의 fold-local 배수는 고정
    from alarm_foldlocal_1103 import final_point
    al = FA.load_alarm_ensemble().assign(model_id=PP_ALARM); pt = final_point(ctx)
    for x in (al, pt): x["date"] = pd.to_datetime(x.date)
    rows = []
    for x in (al, pt):
        mult = {f: E._fit_thr_mult(x[(x.split == "cal") & (x.fold == f)], ctx) for f in FOLDS}
        t = x[x.split == "test"]; t = t[pd.MultiIndex.from_frame(t[CELL]).isin(keep)].copy()
        thr = np.array([ctx[(f, a)]["alarm"] for f, a in zip(t.fold, t.age_group)])
        t["lab"] = t.y_true.values >= thr
        t["al"] = t.y_pred.values >= thr * np.array([mult[f] for f in t.fold])
        rows.append(t[CELL + ["lab", "al"]].assign(model=x.model_id.iloc[0]))
    D = pd.concat(rows).pivot_table(index=CELL, columns="model", values=["lab", "al"]).dropna()
    lab = D["lab"][PP_ALARM].astype(bool); a1 = D["al"][PP_ALARM].astype(bool); a2 = D["al"][PP_POINT].astype(bool)
    cl = pd.Series([f"{x}|{y}" for x, y in zip(D.index.get_level_values("fold"), D.index.get_level_values("age_group"))], index=D.index)
    keys = cl.unique(); grp = {k: np.where(cl.values == k)[0] for k in keys}
    def rec(idx):
        l = lab.values[idx]; return (a1.values[idx] & l).sum() / l.sum() - (a2.values[idx] & l).sum() / l.sum()
    base = rec(np.arange(len(D)))
    bs = [rec(np.concatenate([grp[keys[j]] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(2000)]
    out = dict(recall_diff_pooled=base, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), clusters=len(keys),
               networks_alarm_extra=20, params_extra=20 * 106146)
    pd.DataFrame([out]).to_csv(RES / "review2_1103_m6_alarm_vs_point.csv", index=False)
    print(S.round(3).to_string()); print({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()})


def m7(ctx, keep):
    L = pd.read_csv(RES / "alarm_foldlocal_1103_lead.csv")
    L = L[L.rule == "fold-local"]
    rows = []
    for m in (PP_ALARM, PP_POINT, "lightgbm_anchor / baseline", "ridge_anchor_tuned@strict / baseline", "persistence / baseline"):
        x = L[L.model_id == m]
        for h in (1, 2, 3, 4, "all"):
            y = x if h == "all" else x[x.horizon == h]
            lead = y.lead_op
            cl = y.groupby(["fold", "age_group"])
            keys = list(cl.groups)
            def share(sub): v = sub.lead_op; return float((v >= 0).mean())
            bs = []
            for _ in range(2000):
                pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
                bs.append(share(pd.concat([cl.get_group(k) for k in pick])))
            rows.append(dict(model=m, horizon=h, n_rows=len(y), independent_onsets=len(keys),
                             censored=int(y.censored.sum()), lead_median=lead.median(),
                             early_share=share(y), early_lo=np.percentile(bs, 2.5), early_hi=np.percentile(bs, 97.5),
                             very_early_ge6=float((lead >= 6).mean()), late_lt0=float((lead < 0).mean())))
    T = pd.DataFrame(rows); T.to_csv(RES / "review2_1103_m7_onsets.csv", index=False)
    S = pd.read_csv(RES / "alarm_foldlocal_1103_season.csv")
    S = S[(S.rule == "fold-local") & (S.model_id == PP_ALARM)]
    S["event_base_rate"] = S.events / S.n
    S[["fold", "recall", "far", "ppv", "alarm_rate", "event_base_rate"]].to_csv(RES / "review2_1103_m7_baserate.csv", index=False)
    print(T.round(3).to_string(index=False))
    print(S[["fold", "recall", "far", "ppv", "alarm_rate", "event_base_rate"]].round(3).to_string(index=False),
          "\npooled base rate", round(S.events.sum() / S.n.sum(), 3))


if __name__ == "__main__":
    _, ctx, keep, _ = V.build_common()
    which = sys.argv[1:] or ["m3", "m4", "m6", "m7"]
    for w in which:
        print(f"\n===== {w} =====")
        {"m3": lambda: m3(ctx, keep), "m4": m4, "m6": lambda: m6(ctx, keep), "m7": lambda: m7(ctx, keep)}[w]()
