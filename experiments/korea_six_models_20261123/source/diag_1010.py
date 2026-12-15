"""PP-Former 성능 한계 진단 (2026-10-10). 새 학습 없음, 기존 예측 재집계.

part1  주 분석 예측(폴드별 재선택 PP-Former, Ridge-AT@strict, GBM-AT@strict, 공통 3,941점)으로
       ① 시즌 잡음 대 모델 간 격차 ② 국면별 오차 분해 ③ 학습 범위 밖 외삽 ④ 오차 상관
part2  PP-Former 학습 파일(시드별)로 ⑤ 시드 앙상블의 피크 평탄화 ⑥ 검증→테스트 선택 전이
part3  사전학습 코퍼스 상한(학습 최대 1.2배)과 실제 시즌 정점 비율

진단 전용이다. 여기서 본 테스트 수치로 구성·후보·규칙을 고르지 않는다.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

FOLDS = ["F2", "F3", "F4", "F5"]
CELL = ["fold", "age_group", "horizon", "date"]
PP, RID, GBM = "pp_strict_S1 / strict", "ridge_anchor_tuned@strict / baseline", "lightgbm_anchor_tuned@strict / baseline"
GBMU = "lightgbm_anchor / baseline"
OUT = {}


def part1():
    import eval_1006 as V
    d, ctx, keep, s1 = V.build_common()
    te = d[(d.split == "test") & d.model_id.isin([PP, RID, GBM, GBMU, "persistence / baseline"])].copy()
    te["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(te.fold, te.age_group)]
    te["hi"] = [ctx[(f, a)]["high"] for f, a in zip(te.fold, te.age_group)]
    te["z"] = (te.y_pred - te.y_true).abs() / te.sd
    te["e"] = (te.y_pred - te.y_true) / te.sd

    # ① 시즌 잡음: 시즌별 sMAE, 모델 간 쌍대 차이의 시즌 SD
    S = te.groupby(["model_id", "fold"]).z.mean().unstack()
    OUT["season_sMAE"] = S.round(3).to_dict()
    gaps = {}
    for b in [RID, GBM, GBMU]:
        diff = S.loc[PP] - S.loc[b]
        gaps[b] = dict(mean=round(diff.mean(), 4), sd=round(diff.std(ddof=1), 4),
                       season_sd_of_PP=round(S.loc[PP].std(ddof=1), 3))
    OUT["paired_gap"] = gaps

    # ② 국면별 오차: 고ILI(학습 q90 이상) 대 그 외, 상승기 대 하강기
    w = te.pivot_table(index=CELL, columns="model_id", values="z")
    yv = te.drop_duplicates(CELL).set_index(CELL)
    w = w.join(yv[["y_true", "hi", "sd"]])
    w["regime"] = np.where(w.y_true >= w.hi, "high(>=q90)", "other")
    reg = w.groupby("regime")[[PP, RID, GBM]].agg(["mean", "sum"])
    share = {m: round(float(w.loc[w.regime == "high(>=q90)", m].sum() / w[m].sum()), 3) for m in [PP, RID, GBM]}
    OUT["regime_mean_z"] = {r: {m: round(float(reg.loc[r, (m, "mean")]), 3) for m in [PP, RID, GBM]}
                            for r in reg.index}
    OUT["regime_n"] = w.regime.value_counts().to_dict()
    OUT["error_share_from_high_weeks"] = share
    # 시즌·연령·호라이즌 셀 단위로 상승·하강 국면
    w = w.reset_index().sort_values(CELL)
    w["dy"] = w.groupby(["fold", "age_group", "horizon"]).y_true.diff()
    w["phase"] = np.where(w.dy > 0, "rising", "falling/flat")
    ph = w.groupby("phase")[[PP, RID, GBM]].mean()
    OUT["phase_mean_z"] = ph.round(3).to_dict()

    # ③ 외삽: 실제값이 학습 최대를 넘는 주
    mx = {k: float(np.nanmax(c["y_train"])) for k, c in ctx.items()}
    w["ymax_tr"] = [mx.get((f, a), np.nan) for f, a in zip(w.fold, w.age_group)]
    if w.ymax_tr.notna().any():
        w["beyond"] = w.y_true > w.ymax_tr
        OUT["beyond_train_max"] = {
            "n_points": int(w.beyond.sum()),
            "mean_z": {m: round(float(w.loc[w.beyond, m].mean()), 3) for m in [PP, RID, GBM]},
            "mean_z_within": {m: round(float(w.loc[~w.beyond, m].mean()), 3) for m in [PP, RID, GBM]}}

    # 부호 있는 편향: 고ILI 주에서 과소예측 정도 (z)
    e = te.pivot_table(index=CELL, columns="model_id", values="e").join(yv[["y_true", "hi"]])
    hiw = e.y_true >= e.hi
    OUT["signed_bias_high_weeks"] = {m: round(float(e.loc[hiw, m].mean()), 3) for m in [PP, RID, GBM]}

    # ④ 오차 상관: PP 와 Ridge 의 부호 있는 오차 상관 (같은 주에 같이 틀리는가)
    OUT["signed_error_corr"] = {
        "PP~Ridge": round(float(e[[PP, RID]].corr().iloc[0, 1]), 3),
        "PP~GBM": round(float(e[[PP, GBM]].corr().iloc[0, 1]), 3),
        "Ridge~GBM": round(float(e[[RID, GBM]].corr().iloc[0, 1]), 3)}
    # 단순 평균(진단용)이 얼마나 줄이는가 — 상보성 크기
    a = te.pivot_table(index=CELL, columns="model_id", values="y_pred")
    yt = yv.y_true
    sd = yv.sd
    avg = ((a[PP] + a[RID]) / 2 - yt).abs() / sd
    OUT["avg_PP_Ridge_sMAE(diag)"] = round(float(avg.groupby(level="fold").mean().mean()), 4)

    # 연령군별 원단위 MAE 기여 (원단위 MAE 를 누가 좌우하는가)
    te["ae"] = (te.y_pred - te.y_true).abs()
    ag = te.groupby(["model_id", "fold", "age_group"]).ae.mean().groupby(["model_id", "age_group"]).mean().unstack()
    OUT["native_MAE_by_age"] = ag.loc[[PP, RID, GBM]].round(2).to_dict()
    agz = te.groupby(["model_id", "fold", "age_group"]).z.mean().groupby(["model_id", "age_group"]).mean().unstack()
    OUT["sMAE_by_age"] = agz.loc[[PP, RID, GBM]].round(3).to_dict()
    return d, ctx


def _load_family(fam_file_glob):
    fs = sorted(RES.glob(fam_file_glob))
    cols = ["family", "condition", "fold", "age_group", "horizon", "target_idx", "split", "date",
            "y_true", "y_pred", "seed"]
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in fs], ignore_index=True)
    return d[d.split.isin(["val", "test"])].drop_duplicates(
        ["condition", "fold", "age_group", "horizon", "target_idx", "split", "seed"])


def part2(ctx):
    """⑤ 시드 앙상블 피크 평탄화 ⑥ 검증→테스트 선택 전이 (후보 = 구조 2 × 손실 5, 5시드 앙상블)."""
    res = {}
    allc = []
    for arch in ["d3_nocross", "d3_nomulti"]:
        d = _load_family(f"preds_losszoo_P1b_realtime_s2_{arch}*.csv")
        d = d[~d.family.str.contains("_no(anchor|pool|pre)$")]
        d = d[d.family == f"peakaware_{arch}"]
        d["arch"] = arch
        allc.append(d)
    d = pd.concat(allc, ignore_index=True)
    d["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(d.fold, d.age_group)]
    ns = d.groupby(["arch", "condition"]).seed.nunique()
    res["seeds_per_candidate"] = {f"{a}/{c}": int(n) for (a, c), n in ns.items()}

    # ⑤ 평탄화: A_mse, 셀(폴드×연령×호라이즌×split)별 예측 최대 / 실제 최대
    a = d[d.condition == "A_mse"]
    g = ["arch", "split", "fold", "age_group", "horizon"]
    single = a.groupby(g + ["seed"]).agg(pmax=("y_pred", "max"), ymax=("y_true", "max")).reset_index()
    single["pae"] = (single.pmax - single.ymax).abs() / single.ymax
    single["ratio"] = single.pmax / single.ymax
    en = a.groupby(g + ["date"]).agg(y_pred=("y_pred", "mean"), y_true=("y_true", "first")).reset_index()
    ens = en.groupby(g).agg(pmax=("y_pred", "max"), ymax=("y_true", "max")).reset_index()
    ens["pae"] = (ens.pmax - ens.ymax).abs() / ens.ymax
    ens["ratio"] = ens.pmax / ens.ymax
    flat = {}
    for sp in ["val", "test"]:
        s1 = single[single.split == sp]; e1 = ens[ens.split == sp]
        flat[sp] = dict(single_seed_PAE=round(float(s1.pae.mean()), 3), ensemble_PAE=round(float(e1.pae.mean()), 3),
                        single_seed_peak_ratio=round(float(s1.ratio.mean()), 3),
                        ensemble_peak_ratio=round(float(e1.ratio.mean()), 3))
    res["ensemble_flattening_A_mse"] = flat
    # 시드 간 예측 정점 시점의 흩어짐 (주)
    def argmax_date(x):
        return x.loc[x.y_pred.idxmax(), "date"]
    pk = a[a.split == "test"].groupby(g + ["seed"]).apply(argmax_date).reset_index(name="pdate")
    pk["pdate"] = pd.to_datetime(pk.pdate)
    spread = pk.groupby(g).pdate.agg(lambda s: (s.max() - s.min()).days / 7)
    res["peak_week_spread_across_seeds_test(weeks)"] = round(float(spread.mean()), 2)

    # ⑥ 선택 전이: 후보 10개(구조×손실) 5시드 앙상블의 검증 sMAE 대 테스트 sMAE
    e = d.groupby(["arch", "condition", "split", "fold", "age_group", "horizon", "target_idx"]).agg(
        y_pred=("y_pred", "mean"), y_true=("y_true", "first"), sd=("sd", "first"),
        k=("seed", "nunique")).reset_index()
    e = e[e.k == 5]
    e["z"] = (e.y_pred - e.y_true).abs() / e.sd
    sc = e.groupby(["arch", "condition", "split", "fold"]).z.mean().unstack("split").reset_index()
    rows = []
    for f, s in sc.groupby("fold"):
        s = s.dropna()
        rho = stats.spearmanr(s.val, s.test).correlation
        sel = s.loc[s.val.idxmin()]
        rows.append(dict(fold=f, n_cand=len(s), spearman_val_test=round(rho, 3),
                         test_of_val_selected=round(sel.test, 4), test_best=round(s.test.min(), 4),
                         test_median=round(s.test.median(), 4), test_worst=round(s.test.max(), 4)))
    res["selection_transfer"] = rows
    return res


def part3():
    """사전학습 코퍼스 상한 대 실제 정점: 폴드 학습 최대(연령 통합)의 1.2배 상한 vs 검증·테스트 시즌 정점."""
    from splits import make_folds
    from dataset import FoldData, AGE_GROUPS
    import protocol as P
    rows = []
    for f in make_folds(nested=True):
        fds = [FoldData(f, a, seq_len=16, lag_map=P.lag_map_of("P1b_realtime")) for a in AGE_GROUPS]
        ytr_all = np.concatenate([fd.y_train for fd in fds])
        cap = 1.2 * np.nanmax(ytr_all)
        for fd in fds:
            rows.append(dict(fold=f.fold_id, age=fd.age, train_max=np.nanmax(fd.y_train),
                             val_max=np.nanmax(fd.y[fd.va_idx]) if len(fd.va_idx) else np.nan,
                             test_max=np.nanmax(fd.y[fd.te_idx]) if len(fd.te_idx) else np.nan,
                             pretrain_cap=cap))
    t = pd.DataFrame(rows)
    t["test/train_max"] = t.test_max / t.train_max
    t["val/train_max"] = t.val_max / t.train_max
    return t


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    pd.set_option("display.width", 220, "display.max_columns", 20)
    if which in ("1", "all", "12"):
        d, ctx = part1()
    else:
        ctx = E._fold_ctx()
    if which in ("2", "all", "12"):
        OUT["part2"] = part2(ctx)
    if which in ("3", "all"):
        t = part3()
        t.round(2).to_csv(RES / "diag1010_peak_ratio.csv", index=False)
        print(t.round(2).to_string(index=False))
        OUT["test_over_train_max_mean"] = round(float(t["test/train_max"].mean()), 3)
        OUT["share_age_folds_test_peak_above_train_max"] = round(float((t["test/train_max"] > 1).mean()), 3)
    (RES / f"diag1010_{which}.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))
