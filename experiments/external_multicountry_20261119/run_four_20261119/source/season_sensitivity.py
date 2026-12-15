"""불완전 시즌(2025–26, F5) 제외 민감도 + 표 III/IV 집계 불일치 해명 + 호라이즌별 수치 점검.

사용
  python3 season_sensitivity.py [ours] [proto]
  ours  기본 "peakaware_d3_amp / valsel@ens5"
  proto 기본 "P1b_realtime"

무엇을 하나
  1) rank_p1b.build()로 원고와 같은 모델 집합·검증 선택·시드 앙상블을 만든다.
  2) 시즌 집합 ALL(F2–F5)과 F2–F4 각각에서
     · 표 III 방식  : rank()와 같은 공통 평가점(네 시즌 전부 산출하는 모델 기준) →
                     시즌 안 점 평균 → 시즌 평균            [agg = pt_season_common]
     · 점 풀링      : 같은 공통 평가점을 시즌 구분 없이 평균  [agg = pooled_common]
     · 표 IV 방식   : full()과 같은 전체 평가점(공통 제한 없음) → model_compare.season_metrics
                     (셀 평균 → 시즌) → 함께 가진 시즌 평균    [agg = cell_season_all]
     · 셀 평균·공통 : 공통 평가점에서 season_metrics          [agg = cell_season_common]
     그리고 제안 모델 − 각 비교모델의 시즌 대응 차이(t검정, 부호 수, Holm; model_compare.compare)
     를 표 III 방식과 표 IV 방식 각각으로 낸다.
  3) 호라이즌별: 공통 평가점에서 점 풀링 / 시즌 평균 / 셀 평균 세 가지로 계산해 원고 수치와 대조.

비교군 = 'peakaware'로 시작하지 않는 모든 모델 (원고 표 IV의 23개). 제안 모델만 추가.
D25 이후 생긴 개발 중 계열(peakaware_d3_no*, d3_coreonly 등)은 ours가 아닌 한 빼서
원고 당시의 공통 평가점을 그대로 재현한다 (포함 여부는 로그에 공통점 수로 남긴다).

출력
  results/season_sensitivity_{proto}.csv            모델 × 시즌집합 × 집계 mae_z + Δ·검정
  results/season_sensitivity_{proto}_season.csv     모델 × 시즌 (점 평균·셀 평균)
  results/season_sensitivity_{proto}_horizon.csv    호라이즌별 세 집계
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as RK
import model_compare as MC
from stats_infer import holm
from train import RES

OURS = "peakaware_d3_amp / valsel@ens5"
SETS = {"F2-F5": ["F2", "F3", "F4", "F5"], "F2-F4": ["F2", "F3", "F4"]}
CELL = ["fold", "age_group", "horizon", "date"]
# 원고 수치 (대조용)
PAPER_H = {"peakaware_d3_amp / valsel@ens5": [0.340, 0.434, 0.508, 0.562],
           "ridge_anchor_tuned / baseline": [0.358, 0.467, 0.548, 0.606],
           "colagnn / valsel@ens3": [0.404, 0.503, 0.627, 0.668]}
DEV_PAT = re.compile(r"^(peakaware_d3_no|peakaware_d3_nocross|peakaware_d3_nomulti|"
                     r"peakaware_d3_coreonly|d3_coreonly|peakaware_d3_nocross_)")


def _is_comparator(mid, ours):
    return (not mid.startswith("peakaware")) or mid == ours


def prepare(proto, ours):
    out, pick, ctx = RK.build(proto)
    fam_ours = ours.split(" / ")[0]
    dev = {f for f in out.family.unique() if DEV_PAT.match(f) and f != fam_ours}
    if dev:
        print(f"개발 중 계열 제외(원고 당시 집합 재현): {sorted(dev)}")
        out = out[~out.family.isin(dev)]
    if ours not in set(out.model_id):
        raise SystemExit(f"{ours} 가 build 결과에 없다. 있는 제안계열: "
                         f"{sorted(m for m in out.model_id.unique() if m.startswith('peakaware'))}")
    return out, ctx


def common_mask(out, folds):
    """rank()/full()과 같은 규칙: 해당 시즌 집합을 전부 산출하는 모델만으로 공통 셀을 잡는다."""
    te = out[(out.split == "test") & out.fold.isin(folds)]
    k = te.groupby("model_id").fold.nunique()
    full_models = set(k[k == len(folds)].index)
    tf = te[te.model_id.isin(full_models)]
    cnt = tf.groupby(CELL).model_id.nunique()
    keep = set(cnt[cnt == len(full_models)].index)
    return keep, full_models


def pt_tables(te, ctx):
    te = te.copy()
    te["ae_z"] = RK._aez(te, ctx)
    season = te.groupby(["model_id", "fold"]).ae_z.mean().rename("pt").reset_index()
    cellm = (te.groupby(["model_id", "fold", "age_group", "horizon"]).ae_z.mean()
             .groupby(["model_id", "fold"]).mean().rename("cell").reset_index())
    pooled = te.groupby("model_id").ae_z.mean()
    return te, season.merge(cellm, on=["model_id", "fold"]), pooled


def paired(S, ours, col):
    """S: model_id × fold 표. 제안 − 비교, 함께 가진 시즌. Holm은 비교군 전체에."""
    o = S[S.model_id == ours].set_index("fold")[col]
    rows = []
    for m in sorted(set(S.model_id) - {ours}):
        x = S[S.model_id == m].set_index("fold")[col]
        f = o.index.intersection(x.index)
        d = (o.loc[f] - x.loc[f]).dropna()
        n = len(d)
        r = dict(comparator=m, n_season=n, ours=o.loc[f].mean(), other=x.loc[f].mean(),
                 delta=d.mean(), seasons_ours_better=f"{int((d < 0).sum())}/{n}")
        if n >= 2 and d.std(ddof=1) > 0:
            t, p = stats.ttest_1samp(d, 0.0)
            hw = stats.sem(d) * stats.t.ppf(0.975, n - 1)
            r.update(lo=d.mean() - hw, hi=d.mean() + hw, p=p)
        rows.append(r)
    R = pd.DataFrame(rows)
    R["p_holm"] = holm(R["p"].fillna(1.0).values)
    return R


def run(proto="P1b_realtime", ours=OURS):
    out, ctx = prepare(proto, ours)
    tag = "" if ours == OURS else "_" + ours.split(" / ")[0]
    all_rows, season_rows, hz_rows = [], [], []
    comps = sorted(m for m in set(out.model_id) if _is_comparator(m, ours))
    Ma_cache = {}
    # scope "rank": rank()와 동일 — 개발 변형(비교군 아님)까지 공통집합 계산에 넣는다 (원고 표 III 재현)
    # scope "cmp" : 비교군 + 제안 모델만으로 공통집합을 잡는다 (공정한 공통점)
    for (sname, folds), scope in [(x, sc_) for x in SETS.items() for sc_ in ("rank", "cmp")]:
        o = out[out.fold.isin(folds)]
        keep, full_models = common_mask(o if scope == "rank" else o[o.model_id.isin(comps)], folds)
        te_all = o[o.split == "test"]
        mask = pd.MultiIndex.from_frame(te_all[CELL]).isin(keep)
        te_c = te_all[mask & te_all.model_id.isin(full_models)]
        n_common = len(keep)
        print(f"\n##### {proto} · {sname} · 공통집합 scope={scope}: 공통 평가점 {n_common}개, "
              f"네 시즌(해당 집합) 전부 산출 모델 {len(full_models)}개")

        # --- 표 III 방식 (공통점, 점 평균 → 시즌 평균) + 풀링 + 셀 평균(공통)
        tec, Sc, pooled_c = pt_tables(te_c, ctx)
        # --- 공통 제한 없는 점 평균 (참고)
        _, Sa, pooled_a = pt_tables(te_all, ctx)
        # --- 표 IV 방식: model_compare.season_metrics (셀 평균, seed·경보 지표 포함) 전체점
        if sname not in Ma_cache:
            d_a = o.copy(); d_a["seed"] = 0
            Ma_cache[sname] = MC.season_metrics(d_a, ctx)[["model_id", "fold", "mae_z"]]
        Ma = Ma_cache[sname]
        for S_, lab in ((Sc.assign(scope="common"), "common"), (Sa.assign(scope="all"), "all")):
            season_rows.append(S_.assign(season_set=sname, common_scope=scope))
        if scope == "rank":
            season_rows.append(Ma.rename(columns={"mae_z": "cell_sm"}).assign(
                scope="all_season_metrics", season_set=sname))
        # 집계별 모델 값
        A = pd.DataFrame(index=pd.Index(comps, name="model_id"))
        A["pt_season_common"] = Sc.groupby("model_id").pt.mean()
        A["cell_season_common"] = Sc.groupby("model_id").cell.mean()
        A["pooled_common"] = pooled_c
        A["pt_season_all"] = Sa.groupby("model_id").pt.mean()
        A["pooled_all"] = pooled_a
        A["cell_season_all"] = Ma.groupby("model_id").mae_z.mean()     # 표 IV '자기 시즌' 평균
        A["n_season_all"] = Ma.groupby("model_id").fold.nunique()
        # 시즌 대응 검정 두 방식
        R3 = paired(Sc[Sc.model_id.isin(comps)], ours, "pt").set_index("comparator")
        R4 = paired(Ma[Ma.model_id.isin(comps)].rename(columns={"mae_z": "c"}), ours, "c"
                    ).set_index("comparator")
        for c in ("delta", "lo", "hi", "p", "p_holm", "seasons_ours_better", "n_season"):
            A[f"T3_{c}"] = R3[c]
            A[f"T4_{c}"] = R4[c]
        # 공개 비교: 제안 − 비교 의 '표 수치 차' (각 집계에서 전체 평균끼리)
        for c in ("pt_season_common", "pooled_common", "cell_season_common", "pt_season_all",
                  "pooled_all", "cell_season_all"):
            A[f"diff_{c}"] = A.loc[ours, c] - A[c]
        A = A.reset_index().assign(season_set=sname, common_scope=scope, proto=proto, ours=ours,
                                   n_common_points=n_common)
        all_rows.append(A)

        pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 40)
        show = A[A.model_id != ours].sort_values("T3_delta")
        print(f"\n제안 {ours}: 표III방식 {A.set_index('model_id').loc[ours,'pt_season_common']:.4f}"
              f" · 풀링 {A.set_index('model_id').loc[ours,'pooled_common']:.4f}"
              f" · 표IV방식 {A.set_index('model_id').loc[ours,'cell_season_all']:.4f}")
        print(show[["model_id", "pt_season_common", "T3_delta", "T3_p", "T3_p_holm",
                    "T3_seasons_ours_better", "pooled_common", "diff_pooled_common",
                    "cell_season_all", "T4_delta", "T4_p", "T4_p_holm",
                    "T4_seasons_ours_better", "T4_n_season"]].round(4).to_string(index=False))

        # --- 공통집합을 줄이는 모델과 빠지는 구간 (F2-F5에서만 출력)
        if sname == "F2-F5" and scope == "rank":
            tf = te_all[te_all.model_id.isin(full_models)]
            allcells = tf[CELL].drop_duplicates()
            per = tf.groupby(["model_id", "fold"]).size().unstack("fold")
            print("\n시즌별 산출 점 수가 가장 적은 모델 (공통집합 제한 요인):")
            print(per.sort_values("F2").head(6).to_string())
            ou = te_all[te_all.model_id == ours]
            mk = pd.MultiIndex.from_frame(ou[CELL]).isin(keep)
            ex = ou[~mk]
            print(f"제안 모델 점 {len(ou)}개 중 공통집합 밖 {len(ex)}개; 시즌별 "
                  + ", ".join(f"{f}:{n}" for f, n in ex.fold.value_counts().sort_index().items()))
            for f in ("F2", "F5"):
                e = ex[ex.fold == f]
                if len(e):
                    print(f"  {f} 제외 표적일 범위 {e.date.min().date()} ~ {e.date.max().date()}")
            ex2 = RK._aez(ex, ctx) if len(ex) else pd.Series(dtype=float)
            rid = te_all[te_all.model_id == "ridge_anchor_tuned / baseline"]
            rex = rid[~pd.MultiIndex.from_frame(rid[CELL]).isin(keep)]
            print(f"  공통집합 밖 점의 mae_z: 제안 {ex2.mean():.4f} / ridge_anchor_tuned "
                  f"{RK._aez(rex, ctx).mean():.4f}")

        # --- 연령군별 (공통 평가점)
        for how in ("pooled", "pt_season"):
            if how == "pooled":
                g = tec.groupby(["model_id", "age_group"]).ae_z.mean()
            else:
                g = (tec.groupby(["model_id", "age_group", "fold"]).ae_z.mean()
                     .groupby(["model_id", "age_group"]).mean())
            hz_rows.append(g.rename("mae_z").reset_index()
                           .assign(agg=how, season_set=sname, common_scope=scope, horizon=np.nan))

        # --- 호라이즌별
        for how in ("pooled", "pt_season", "cell_season"):
            if how == "pooled":
                h = tec.groupby(["model_id", "horizon"]).ae_z.mean()
            elif how == "pt_season":
                h = (tec.groupby(["model_id", "horizon", "fold"]).ae_z.mean()
                     .groupby(["model_id", "horizon"]).mean())
            else:
                h = (tec.groupby(["model_id", "horizon", "fold", "age_group"]).ae_z.mean()
                     .groupby(["model_id", "horizon", "fold"]).mean()
                     .groupby(["model_id", "horizon"]).mean())
            h = h.rename("mae_z").reset_index().assign(agg=how, season_set=sname, common_scope=scope)
            hz_rows.append(h)

    R = pd.concat(all_rows, ignore_index=True)
    R.to_csv(RES / f"season_sensitivity_{proto}{tag}.csv", index=False)
    pd.concat(season_rows, ignore_index=True).to_csv(
        RES / f"season_sensitivity_{proto}{tag}_season.csv", index=False)
    H = pd.concat(hz_rows, ignore_index=True)
    H.to_csv(RES / f"season_sensitivity_{proto}{tag}_horizon.csv", index=False)

    print("\n##### 호라이즌별 (공통 평가점) — 원고 수치 대조")
    for m, ref in PAPER_H.items():
        mm = ours if m.startswith("peakaware") else m
        for sname, scope in [(a, b) for a in SETS for b in ("rank", "cmp")]:
            for how in ("pooled", "pt_season", "cell_season"):
                v = H[(H.model_id == mm) & (H["agg"] == how) & (H.season_set == sname)
                      & (H.common_scope == scope) & H.horizon.notna()] \
                    .sort_values("horizon").mae_z.values
                print(f"{mm:38s} {sname} {scope:4s} {how:11s} " + " ".join(f"{x:.3f}" for x in v)
                      + f"  mean={np.mean(v):.3f}" + (f"   원고 {ref}" if how == "pooled" else ""))
    print("\n##### 연령군별 (공통 평가점) — 원고: 19-49 0.435 vs 0.479, 50-64 0.355 vs 0.365")
    A_ = H[H.age_group.notna()] if "age_group" in H else H.iloc[0:0]
    for sname, scope in [(a, b) for a in SETS for b in ("rank", "cmp")]:
        for how in ("pooled", "pt_season"):
            t = A_[(A_["agg"] == how) & (A_.season_set == sname) & (A_.common_scope == scope) &
                   A_.model_id.isin([ours, "ridge_anchor_tuned / baseline", "colagnn / valsel@ens3"])]
            print(f"-- {sname} {scope} {how}")
            print(t.pivot_table(index="model_id", columns="age_group", values="mae_z")
                  .round(3).to_string())
    return R, H


if __name__ == "__main__":
    ours = sys.argv[1] if len(sys.argv) > 1 else OURS
    proto = sys.argv[2] if len(sys.argv) > 2 else "P1b_realtime"
    run(proto, ours)
