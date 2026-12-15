"""JAEHONG Major 2·3 집계: 같은 데이터·목적함수·보정·ensemble 조건의 비교.

모든 팔에 최종 PP-Former와 같은 후처리를 적용한다.
  점예측: 4변형(A1–A4) × 5시드 C_pinball75 예측 균등 평균 → 그 팔의 보정 시즌에서 폴드×호라이즌 배율 k ∈ [0.80,1.40]
          (sMAE 최소) → 테스트 1회 적용. 공통 평가점 4,690(eval_1006.build_common의 keep).
  경보:   4변형 × 5시드 weight_hi_L0.4 평균(배율 없음) → fold-local FAR 0.15 임계.
팔
  PP-Former 최종       peakaware_cj_A{1-4}            (M2·M3 기준)
  PP-Former nopeak     peakaware_cj_A{1-4}_nopeak     (M3: pooling OFF + residual 0)
  PatchTST matched     patchtst_vanilla_m69_A{1-4}    (M2)
  DLinear matched      dlinear_m69_A{1-4}             (M2)
비교: 4시즌 대응 차(팔 − PP 최종), 95% t 구간, 우세 시즌 수. 비용: network 수, network당·전체 파라미터, 학습 벽시계.
사용: python m23_eval_1103.py [arm ...]   (없으면 파일이 있는 팔 전부)
출력: results/m23_1103_{season,summary,compare,cost}.csv
"""
import sys, re, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import eval_1006 as V, eval_ext as E
from train import RES

KEY = ["fold", "age_group", "horizon", "date", "split"]
CELL = ["fold", "age_group", "horizon", "date"]
G = np.round(np.arange(0.80, 1.41, 0.02), 2)
FOLDS = ("F2", "F3", "F4", "F5")
POINT, ALARM = "C_pinball75", "weight_hi_L0.4"


def arm_files():
    A = {}
    A["PP-Former final"] = ("pp", [f"peakaware_cj_A{i}" for i in range(1, 5)],
                            lambda: sorted(RES.glob("preds_losszoo_P1b_realtime_s2_cj_A[1-4]_hb*.csv")))
    A["PP-Former nopeak"] = ("pp", [f"peakaware_cj_A{i}_nopeak" for i in range(1, 5)],
                             lambda: sorted(RES.glob("preds_losszoo_P1b_realtime_s2_cj_A[1-4]_nopeak_*.csv")))
    for fam, nm in (("patchtst_vanilla", "PatchTST matched"), ("dlinear", "DLinear matched")):
        A[nm] = ("dl", [f"{fam}_m69_A{i}" for i in range(1, 5)],
                 lambda fam=fam: sorted(RES.glob(f"preds_m69_P1b_realtime_{fam}_A[1-4]_*.csv")))
    return A


def load(fams, files, cond):
    parts = []
    for f in files():
        for ch in pd.read_csv(f, usecols=KEY + ["family", "condition", "seed", "y_true", "y_pred"], chunksize=500_000):
            ch = ch[ch.family.isin(fams) & (ch.condition == cond) & ch.split.isin(["cal", "test"])]
            if len(ch): parts.append(ch)
    if not parts: return None
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d.date, format="mixed").dt.normalize()
    ns = d.groupby("family").seed.nunique()
    if len(ns) != 4 or (ns != 5).any():
        print(f"  incomplete {cond}: {ns.to_dict()}"); return None
    v = d.groupby(KEY + ["family"], observed=True).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                                         n=("seed", "nunique")).reset_index()
    v = v[v.n == 5]
    e = v.groupby(KEY, observed=True).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                          nv=("family", "nunique")).reset_index()
    return e[e.nv == 4].drop(columns="nv")


def calibrate(e, ctx):
    e = e.copy(); e["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(e.fold, e.age_group)]
    cal = e[e.split == "cal"]
    sm = lambda g, k: (np.abs(k * g.y_pred - g.y_true) / g.sd).groupby(g.age_group).mean().mean()
    kfh = {(f, h): float(G[np.argmin([sm(cal[(cal.fold == f) & (cal.horizon == h)], k) for k in G])])
           for f in FOLDS for h in (1, 2, 3, 4)}
    e["y_pred"] = e.y_pred * [kfh[(f, h)] for f, h in zip(e.fold, e.horizon)]
    return e.drop(columns="sd"), kfh


def season_scores(te, ctx):
    te = te.assign(ae=(te.y_pred - te.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(te.fold, te.age_group)],
                   hi=[y >= ctx[(f, a)]["high"] for y, f, a in zip(te.y_true, te.fold, te.age_group)])
    s = te.groupby(["fold", "age_group", "horizon"]).ae.mean().groupby("fold").mean().rename("sMAE")
    hb = te[te.hi].assign(b=lambda x: (x.y_pred - x.y_true) / [ctx[(f, a)]["sd"] for f, a in zip(x.fold, x.age_group)])
    return pd.concat([s, te.groupby("fold").apply(lambda x: (x.y_pred - x.y_true).abs().mean()).rename("MAE"),
                      te[te.hi].groupby("fold").ae.mean().rename("high_sMAE"),
                      hb.groupby("fold").b.mean().rename("high_bias_z")], axis=1)


def alarm_scores(e, ctx):
    rows = []
    for f in FOLDS:
        m = E._fit_thr_mult(e[(e.split == "cal") & (e.fold == f)], ctx)
        g = e[(e.split == "test") & (e.fold == f)]
        thr = np.array([ctx[(f, a)]["alarm"] for a in g.age_group]); lab = g.y_true.values >= thr
        al = g.y_pred.values >= m * thr
        rows.append(dict(fold=f, alarm_mult=m, recall=(al & lab).sum() / lab.sum(), far=(al & ~lab).sum() / (~lab).sum(),
                         ppv=(al & lab).sum() / max(al.sum(), 1)))
    return pd.DataFrame(rows).set_index("fold")


def n_params(kind, fam):
    import torch, train as T, dl_baselines as DB, improve_stage2 as S
    from dataset import FEATURES
    if kind == "pp":
        v = fam.replace("peakaware_", "")
        _, ab = S.VARIANTS[v]
        best = json.loads((RES / "BEST_CONFIG.json").read_text())
        m, _ = T.build_model(T.TrainConfig(**{k: v_ for k, v_ in best.items() if k != "pretrain_sources"}),
                             {"pretrain_sources": ["big"], **ab}, 8 if "_A3" in fam or "_A4" in fam else 7)
    else:
        name = fam.split("_m69")[0]
        m = DB.ARCH[name](seq_len=16, pred_len=4, c_in=len(FEATURES))
    return sum(p.numel() for p in m.parameters())


def train_minutes():
    """lane 로그의 START/END로 팔·손실별 벽시계(분, 동시 실행 중 측정)."""
    out = {}
    for f in (RES / "logs").glob("lane_*.txt"):
        st = None
        for line in f.read_text(errors="ignore").splitlines():
            m = re.match(r"== (\S+ \S+) (START|END) (.*?)( rc=\d+)?$", line)
            if not m: continue
            if m.group(2) == "START": st = pd.Timestamp(m.group(1))
            elif st is not None:
                out[m.group(3).strip()] = (pd.Timestamp(m.group(1)) - st).total_seconds() / 60; st = None
    return out


def main(arms=None):
    ctx = E._fold_ctx()
    _, _, keep, _ = V.build_common()
    A = arm_files(); arms = arms or list(A)
    seas, summ, cost = [], [], []
    for nm in arms:
        kind, fams, files = A[nm]
        ep = load(fams, files, POINT)
        if ep is None: print("skip point", nm); continue
        ep, kfh = calibrate(ep, ctx)
        te = ep[(ep.split == "test")]
        te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
        S = season_scores(te, ctx)
        ea = load(fams, files, ALARM)
        if ea is not None:
            S = S.join(alarm_scores(ea, ctx))
        S = S.reset_index().assign(arm=nm, n_points=len(te)); seas.append(S)
        t0 = time.time()
        p = n_params(kind, fams[0])
        cost.append(dict(arm=nm, networks_point=20, networks_alarm=20 if ea is not None else 0,
                         params_per_network=p, params_total=p * (20 + (20 if ea is not None else 0))))
    S = pd.concat(seas, ignore_index=True); S.to_csv(RES / "m23_1103_season.csv", index=False)
    M = S.groupby("arm").mean(numeric_only=True); M.to_csv(RES / "m23_1103_summary.csv")
    ref = S[S.arm == "PP-Former final"].set_index("fold")
    rows = []
    for nm in S.arm.unique():
        if nm == "PP-Former final": continue
        x = S[S.arm == nm].set_index("fold")
        for met in ("sMAE", "high_sMAE", "recall"):
            if met not in x or met not in ref: continue
            dlt = (x[met] - ref[met]).dropna(); n = len(dlt)
            ci = stats.t.interval(0.95, n - 1, dlt.mean(), dlt.std(ddof=1) / np.sqrt(n)) if n > 1 else (np.nan, np.nan)
            better = (dlt < 0) if met != "recall" else (dlt > 0)
            rows.append(dict(arm=nm, metric=met, delta_arm_minus_final=dlt.mean(), lo=ci[0], hi=ci[1],
                             p=stats.ttest_1samp(dlt, 0).pvalue if n > 1 else np.nan,
                             seasons_arm_better=f"{int(better.sum())}/{n}"))
    C = pd.DataFrame(rows); C.to_csv(RES / "m23_1103_compare.csv", index=False)
    tm = train_minutes()
    K = pd.DataFrame(cost); K.to_csv(RES / "m23_1103_cost.csv", index=False)
    (RES / "m23_1103_train_minutes.json").write_text(json.dumps(tm, indent=1, ensure_ascii=False))
    pd.set_option("display.width", 250)
    print(M.round(3).to_string()); print(C.round(3).to_string(index=False)); print(K.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
