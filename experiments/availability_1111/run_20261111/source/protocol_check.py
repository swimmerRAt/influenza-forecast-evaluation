"""프로토콜 비교 점검 — "지연을 더 준 P1(보수적)이 주 프로토콜 P1b보다 정확하다"는 역전이 진짜인가.

원고 §VI-B:  hindcast(P0) DLinear/LSTM 0.517/0.506, P1b 0.646/0.657, P1 0.625/0.624.

점검 항목
  1) 출처 재현 — 여러 집계 정의로 여섯 숫자를 다시 만들어 어느 정의에서 나왔는지 찾는다.
  2) 엄격 대응 비교 — 같은 모델·같은 조건(A_mse)·세 프로토콜이 모두 가진 시드(0,1,2)·
     세 프로토콜 평가점의 교집합·같은 시즌 평균으로 다시 잰다.
  3) 역전이 남으면 어디서 나오는지 — 시즌·연령군·호라이즌별 분해, 그리고 시드 잡음의 크기.

평가점 키는 (fold, age_group, horizon, target_idx). 프로토콜마다 지연만큼 입력창이 길어져
시즌 앞머리 몇 점이 빠지므로(P0 ⊃ P1b ⊃ P1) 교집합을 잡아야 같은 표적을 비교한다.

출력
  results/protocol_check.csv          정의 × 프로토콜 × 모델 mae_z (long)
  results/protocol_check_strata.csv   엄격 대응 기준 시즌·연령·호라이즌 분해
  results/log_protocol_check.txt      (실행 시 tee)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

PROTOS = ["P0_hindcast", "P1b_realtime", "P1_realtime"]
DL = ["dlinear", "lstm", "gru", "nlinear", "patchtst_vanilla"]
BASE = ["persistence", "ridge", "ridge_anchor", "ridge_anchor_tuned", "lightgbm",
        "lightgbm_anchor", "lightgbm_anchor_tuned", "lightgbm_tuned", "sarima", "drift",
        "hist_avg", "seasonal_naive", "serfling", "seir_eakf"]
KEY = ["fold", "age_group", "horizon", "target_idx"]
PAPER = {("P0_hindcast", "dlinear"): 0.517, ("P0_hindcast", "lstm"): 0.506,
         ("P1b_realtime", "dlinear"): 0.646, ("P1b_realtime", "lstm"): 0.657,
         ("P1_realtime", "dlinear"): 0.625, ("P1_realtime", "lstm"): 0.624}


def load_dl(proto, fams=DL, cond=("A_mse",), splits=("test",)):
    use = ["family", "condition", "seed", "split"] + KEY + ["y_true", "y_pred"]
    parts = []
    for f in sorted(RES.glob(f"preds_losszoo_{proto}*.csv")):
        for d in pd.read_csv(f, usecols=use, chunksize=2_000_000,
                             dtype={"family": str, "condition": str, "split": str}):
            d = d[d.family.isin(fams) & d.condition.isin(cond) & d.split.isin(splits)]
            if len(d):
                d = d.assign(src=f.name)
                parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["seed"] = d.seed.astype(int)
    # 같은 (family, condition, seed)가 두 파일에 있으면 중복이다 — 먼저 나온 파일만 쓴다
    first = d.groupby(["family", "condition", "seed"]).src.transform("first")
    return d[d.src == first].drop(columns="src")


def load_base(proto, fams=BASE):
    d = pd.read_csv(RES / f"preds_baselines_{proto}.csv")
    d = d[d.family.isin(fams) & (d.split == "test")]
    d = d.assign(condition="baseline", seed=0)
    return d[["family", "condition", "seed", "split"] + KEY + ["y_true", "y_pred"]]


def add_aez(d, ctx):
    sd = pd.Series({k: v["sd"] for k, v in ctx.items()})
    idx = pd.MultiIndex.from_arrays([d.fold, d.age_group])
    d = d.copy()
    d["ae_z"] = (d.y_pred - d.y_true).abs().values / sd.reindex(idx).values
    return d


def agg(d, how):
    """d: 한 모델(혹은 한 모델·시드)의 test 점. how별 mae_z."""
    if how == "pt_season":       # rank_p1b.rank(): 시즌 안 점 평균 → 시즌 평균
        return d.groupby("fold").ae_z.mean().mean()
    if how == "cell_season":     # model_compare.season_metrics(): 셀 평균 → 시즌 → 시즌 평균
        c = d.groupby(["fold", "age_group", "horizon"]).ae_z.mean()
        return c.groupby("fold").mean().mean()
    if how == "pooled":          # 점 풀링
        return d.ae_z.mean()
    raise ValueError(how)


def ensemble(d, seeds):
    x = d[d.seed.isin(seeds)]
    g = x.groupby(["family", "condition"] + KEY, observed=True).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean"), k=("seed", "nunique")).reset_index()
    return g[g.k == len(seeds)].drop(columns="k")


def main():
    ctx = E._fold_ctx()
    raw = {}
    for p in PROTOS:
        dl = load_dl(p)
        b = load_base(p)
        raw[p] = pd.concat([dl, b], ignore_index=True)
        s = dl.groupby("family").seed.unique().map(sorted)
        print(f"[{p}] DL 시드: " + "; ".join(f"{k}={list(v)}" for k, v in s.items()))
        print(f"[{p}] 평가점(시드0 dlinear) = "
              f"{len(dl[(dl.family=='dlinear')&(dl.seed==0)])}")

    # --- 평가점 교집합 (세 프로토콜 · 해당 모델 기준) ---
    def pts(p, fam):
        x = raw[p][raw[p].family == fam]
        return set(map(tuple, x[KEY].drop_duplicates().values))

    rows = []
    fams = [f for f in DL + BASE if all((raw[p].family == f).any() for p in PROTOS)]
    # 모든 모델·세 프로토콜의 공통 평가점 (프로토콜 간 + 모델 간)
    common_all = None
    for f in fams:
        for p in PROTOS:
            s = pts(p, f)
            common_all = s if common_all is None else common_all & s
    common_all_df = pd.DataFrame(list(common_all), columns=KEY)
    print(f"세 프로토콜·{len(fams)}개 모델 공통 평가점: {len(common_all_df)}")

    for fam in fams:
        inter = pts(PROTOS[0], fam) & pts(PROTOS[1], fam) & pts(PROTOS[2], fam)
        inter_df = pd.DataFrame(list(inter), columns=KEY)
        seeds_by_p = {p: sorted(raw[p][raw[p].family == fam].seed.unique()) for p in PROTOS}
        shared = sorted(set.intersection(*[set(v) for v in seeds_by_p.values()]))
        for p in PROTOS:
            d = add_aez(raw[p][raw[p].family == fam], ctx)
            allseeds = seeds_by_p[p]
            for pts_mode, sub in (("own", d), ("common_proto", d.merge(inter_df, on=KEY)),
                                  ("common_all", d.merge(common_all_df, on=KEY))):
                for seed_mode, seeds in (("shared", shared), ("all", allseeds)):
                    if not seeds:
                        continue
                    x = sub[sub.seed.isin(seeds)]
                    for how in ("pt_season", "cell_season", "pooled"):
                        # 시드별 지표 → 평균 (시드 수준)
                        v_seed = np.mean([agg(g, how) for _, g in x.groupby("seed")])
                        rows.append(dict(protocol=p, family=fam, points=pts_mode,
                                         seeds=seed_mode, n_seed=len(seeds), aggregation=how,
                                         treat="seed_mean", mae_z=v_seed,
                                         n_points=len(x) // max(len(seeds), 1)))
                        if len(seeds) > 1:
                            en = add_aez(ensemble(x, seeds), ctx)
                            rows.append(dict(protocol=p, family=fam, points=pts_mode,
                                             seeds=seed_mode, n_seed=len(seeds), aggregation=how,
                                             treat=f"ens{len(seeds)}", mae_z=agg(en, how),
                                             n_points=len(en)))
    R = pd.DataFrame(rows)
    R["paper"] = [PAPER.get((p, f), np.nan) for p, f in zip(R.protocol, R.family)]
    R.to_csv(RES / "protocol_check.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 500)
    # --- 1) 출처 재현: 논문 숫자와 가장 가까운 정의 ---
    print("\n=== 1) 논문 여섯 숫자의 출처 탐색 (|차이| 오름차순 상위) ===")
    Rp = R[R.family.isin(["dlinear", "lstm"])].copy()
    Rp["absdiff"] = (Rp.mae_z - Rp.paper).abs()
    for (p, f), g in Rp.groupby(["protocol", "family"]):
        print(f"\n-- {p} {f} (논문 {PAPER[(p, f)]})")
        print(g.sort_values("absdiff").head(6)[["points", "seeds", "n_seed", "treat", "aggregation",
                                                 "mae_z", "absdiff"]].round(4).to_string(index=False))

    # --- 2) 엄격 대응 ---
    print("\n=== 2) 엄격 대응: A_mse, 공유 시드, 세 프로토콜 교집합 평가점 ===")
    for treat_sel in ("seed_mean", "ens"):
        m = R[(R.points == "common_proto") & (R.seeds == "shared") & (R["aggregation"] == "pt_season")]
        m = m[m.treat.str.startswith(treat_sel)]
        t = m.pivot_table(index="family", columns="protocol", values="mae_z")[PROTOS]
        t["P1-P1b"] = t.P1_realtime - t.P1b_realtime
        t["P1b-P0"] = t.P1b_realtime - t.P0_hindcast
        print(f"\n[{treat_sel}] (pt_season)")
        print(t.round(4).to_string())
    return R


def strata(fams=("dlinear", "lstm", "gru", "nlinear", "patchtst_vanilla",
                 "ridge_anchor_tuned", "lightgbm_anchor_tuned", "persistence", "ridge")):
    """P1 − P1b 차이를 시즌·연령·호라이즌으로 분해 (공유 시드 앙상블 · 교집합 평가점)."""
    ctx = E._fold_ctx()
    ds = {}
    for p in ("P1b_realtime", "P1_realtime"):
        ds[p] = pd.concat([load_dl(p, fams=[f for f in fams if f in DL]),
                           load_base(p, fams=[f for f in fams if f not in DL])])
    out = []
    for fam in fams:
        a = ds["P1b_realtime"]; b = ds["P1_realtime"]
        a = a[a.family == fam]; b = b[b.family == fam]
        shared = sorted(set(a.seed) & set(b.seed) & ({0, 1, 2} if fam in DL else {0}))
        ea = add_aez(ensemble(a, shared), ctx); eb = add_aez(ensemble(b, shared), ctx)
        j = ea.merge(eb[KEY + ["ae_z", "y_pred"]], on=KEY, suffixes=("_p1b", "_p1"))
        j["d"] = j.ae_z_p1 - j.ae_z_p1b
        for by in ("fold", "age_group", "horizon"):
            g = j.groupby(by).agg(p1b=("ae_z_p1b", "mean"), p1=("ae_z_p1", "mean"),
                                  d=("d", "mean"), n=("d", "size")).reset_index()
            g = g.rename(columns={by: "level"}); g["by"] = by; g["family"] = fam
            out.append(g)
        # 시즌 평균 기준 총합
        tot = j.groupby("fold")[["ae_z_p1b", "ae_z_p1"]].mean().mean()
        out.append(pd.DataFrame([dict(level="ALL(season-avg)", by="all", family=fam,
                                      p1b=tot.ae_z_p1b, p1=tot.ae_z_p1,
                                      d=tot.ae_z_p1 - tot.ae_z_p1b, n=len(j))]))
    S = pd.concat(out, ignore_index=True)[["family", "by", "level", "n", "p1b", "p1", "d"]]
    S.to_csv(RES / "protocol_check_strata.csv", index=False)
    print("\n=== 3) P1 − P1b 분해 (공유 시드 앙상블, 교집합 평가점; 음수 = P1이 더 정확) ===")
    print(S.round(4).to_string(index=False))
    return S


def seed_noise(fams=("dlinear", "lstm", "gru", "nlinear")):
    """P1 − P1b 차이가 시드 잡음 안에 드는가.

    (a) 시드별 단일 모델 mae_z (P1b 0–4, P1 0–9) — 학습 배치(실행일)별 차이도 함께 본다
    (b) 두 프로토콜이 **함께 가진** 시드 부분집합별 대응 앙상블 차이: {0,1,2}, {3,4}, {0..4}
    (c) P1 시드 0–9에서 3시드 앙상블을 여러 조합으로 뽑은 분포 (앙상블 자체의 흔들림)
    모든 값은 두 프로토콜 교집합 평가점, pt_season.
    """
    ctx = E._fold_ctx()
    D = {p: load_dl(p, fams=list(fams)) for p in ("P1b_realtime", "P1_realtime")}
    rng = np.random.default_rng(0)
    rows, per = [], []
    for fam in fams:
        a = D["P1b_realtime"]; b = D["P1_realtime"]
        a = a[a.family == fam]; b = b[b.family == fam]
        inter = a[KEY].drop_duplicates().merge(b[KEY].drop_duplicates(), on=KEY)
        a = add_aez(a.merge(inter, on=KEY), ctx); b = add_aez(b.merge(inter, on=KEY), ctx)
        for p, x in (("P1b_realtime", a), ("P1_realtime", b)):
            for s_, g in x.groupby("seed"):
                per.append(dict(family=fam, protocol=p, seed=s_, mae_z=agg(g, "pt_season")))
        for name, ss in (("s012", [0, 1, 2]), ("s34", [3, 4]), ("s0-4", [0, 1, 2, 3, 4])):
            if not (set(ss) <= set(a.seed) and set(ss) <= set(b.seed)):
                continue
            va = agg(add_aez(ensemble(a, ss), ctx), "pt_season")
            vb = agg(add_aez(ensemble(b, ss), ctx), "pt_season")
            rows.append(dict(family=fam, what=f"matched_ens_{name}", p1b=va, p1=vb, d=vb - va))
        seeds = sorted(b.seed.unique())
        combos = {tuple(sorted(rng.choice(seeds, 3, replace=False))) for _ in range(80)}
        vals = [agg(add_aez(ensemble(b, list(c)), ctx), "pt_season") for c in combos]
        rows.append(dict(family=fam, what=f"P1_ens3_combos(n={len(vals)})", p1=np.mean(vals),
                         sd=np.std(vals, ddof=1), lo=np.min(vals), hi=np.max(vals)))
    T = pd.DataFrame(rows); P = pd.DataFrame(per)
    print("\n=== 4) 시드 잡음 — 대응 앙상블(두 프로토콜 공통 시드) 및 P1 3시드 조합 분포 ===")
    print(T.round(4).to_string(index=False))
    print("\n=== 4b) 시드별 단일 모델 mae_z ===")
    print(P.pivot_table(index=["family", "seed"], columns="protocol", values="mae_z").round(4).to_string())
    T.to_csv(RES / "protocol_check_seednoise.csv", index=False)
    P.to_csv(RES / "protocol_check_perseed.csv", index=False)
    return T, P


def rerun(fams=("dlinear", "lstm"), seeds=(0, 1, 2), protos=PROTOS):
    """현행 코드로 CPU 재학습 (A_mse, 같은 시드) — P1 실행(09-16~19)과 P1b 실행(09-22) 사이의
    코드 변경(train.py·models.py 09-21 수정)이 역전을 만들었는지 가린다.
    결과는 preds_losszoo_* 글롭에 걸리지 않는 이름으로 따로 저장한다."""
    import torch
    torch.set_num_threads(8)
    import dl_baselines as DB
    out = RES / "protocol_check_rerun_preds.csv"
    parts = [pd.read_csv(out)] if out.exists() else []
    done = set()
    if parts:
        done = set(map(tuple, parts[0][["protocol", "family"]].drop_duplicates().values))
    for p in protos:
        for fam in fams:
            if (p, fam) in done:
                continue
            base = dict(anchor=True, protocol=p, nested_folds=True, loss_name="mse",
                        peak_area_weight=0.0)
            df = DB.main(names=[fam], seeds=seeds, base_cfg=base, splits=("test",), save=False)
            df["family"] = fam; df["condition"] = "A_mse"; df["protocol"] = p
            parts.append(df)
            pd.concat(parts, ignore_index=True).to_csv(out, index=False)
            print(f"  재학습 {p} {fam} 완료 (DEVICE={DB.DEVICE})", flush=True)
    d = pd.concat(parts, ignore_index=True)
    ctx = E._fold_ctx()
    rows = []
    for fam in fams:
        x = d[d.family == fam]
        inter = None
        for p in protos:
            s_ = set(map(tuple, x[x.protocol == p][KEY].drop_duplicates().values))
            inter = s_ if inter is None else inter & s_
        inter = pd.DataFrame(list(inter), columns=KEY)
        for p in protos:
            xp = x[x.protocol == p].merge(inter, on=KEY)
            en = add_aez(ensemble(xp, list(seeds)), ctx)
            old = add_aez(ensemble(load_dl(p, fams=[fam]).merge(inter, on=KEY), list(seeds)), ctx)
            rows.append(dict(family=fam, protocol=p, rerun_cpu=agg(en, "pt_season"),
                             original=agg(old, "pt_season"),
                             **{f"rerun_{f}": v for f, v in en.groupby("fold").ae_z.mean().items()}))
    T = pd.DataFrame(rows)
    print("\n=== 5) 현행 코드 CPU 재학습 (A_mse, 시드 0-2 앙상블, 교집합 평가점, pt_season) ===")
    print(T.round(4).to_string(index=False))
    T.to_csv(RES / "protocol_check_rerun.csv", index=False)
    return T


def dr_sweep(fams=("dlinear", "lstm"), seeds=(0, 1, 2), lags=(0, 1, 2, 3, 4)):
    """검출률 지연만 0–4주로 바꾸고(ILI 1주 고정) + 검출률 제거(상수화)판을 CPU로 재학습한다.
    지연이 길수록 좋아진다면 → '검출률이 이 모델들에 해롭다(과적합·비정상성)'가 원인.
    PROTOCOLS는 메모리에서만 확장한다 (protocol.py 파일은 건드리지 않는다)."""
    import torch
    torch.set_num_threads(8)
    import protocol as PR, dataset as DS, dl_baselines as DB
    from protocol import _DR_FAMILY
    out = RES / "protocol_check_drsweep_preds.csv"
    parts = [pd.read_csv(out)] if out.exists() else []
    done = set(map(tuple, parts[0][["variant", "family"]].drop_duplicates().values)) if parts else set()
    orig = DS.FoldData._apply_lags

    def _drop_dr(self, X):
        X = orig(self, X)
        for c in _DR_FAMILY:
            if c in self.features:
                X[:, self.features.index(c)] = 0.0
        return X

    variants = [(f"dr{k}", dict(ili=1, dr=k), False) for k in lags] + [("dr_off", dict(ili=1, dr=1), True)]
    for name, spec, drop in variants:
        PR.PROTOCOLS[f"X_{name}"] = dict(spec, desc="sweep")
        DS.FoldData._apply_lags = _drop_dr if drop else orig
        for fam in fams:
            if (name, fam) in done:
                continue
            base = dict(anchor=True, protocol=f"X_{name}", nested_folds=True, loss_name="mse",
                        peak_area_weight=0.0)
            df = DB.main(names=[fam], seeds=seeds, base_cfg=base, splits=("test",), save=False)
            df["family"] = fam; df["condition"] = "A_mse"; df["variant"] = name
            parts.append(df)
            pd.concat(parts, ignore_index=True).to_csv(out, index=False)
            print(f"  {name} {fam} 완료", flush=True)
    DS.FoldData._apply_lags = orig
    d = pd.concat(parts, ignore_index=True)
    ctx = E._fold_ctx()
    rows = []
    for fam in fams:
        x = d[d.family == fam]
        inter = None
        for v in x.variant.unique():
            s_ = set(map(tuple, x[x.variant == v][KEY].drop_duplicates().values))
            inter = s_ if inter is None else inter & s_
        inter = pd.DataFrame(list(inter), columns=KEY)
        for v, g in x.groupby("variant"):
            en = add_aez(ensemble(g.merge(inter, on=KEY), list(seeds)), ctx)
            r = dict(family=fam, variant=v, mae_z=agg(en, "pt_season"), n_points=len(en))
            r.update({f"F{k[1:]}": val for k, val in en.groupby("fold").ae_z.mean().items()})
            sm = [agg(add_aez(g[g.seed == s_].merge(inter, on=KEY), ctx), "pt_season") for s_ in seeds]
            r["single_seed_mean"] = np.mean(sm)
            rows.append(r)
    T = pd.DataFrame(rows)
    print("\n=== 6) 검출률 지연 스윕 (ILI 1주 고정, A_mse 3시드 앙상블, 공통점, pt_season) ===")
    print(T.round(4).to_string(index=False))
    T.to_csv(RES / "protocol_check_drsweep.csv", index=False)
    return T


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "drsweep":
        dr_sweep()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "rerun":
        rerun()
        sys.exit()
    main()
    strata()
    seed_noise()
