"""동결 전향 평가 (docs/protocol_1011_prospective_freeze.md). 봉인을 열기 전에 작성·해시 기록.

사용
  python3 prospective_score.py check  FROZEN.json   # 봉인 자료 없이: 동결 모델을 개발 패널의 F5 테스트(≤CUTOFF)에
                                                    # 다시 예측해 저장된 회고 예측과 일치하는지 확인
  python3 prospective_score.py score  FROZEN.json   # 봉인 자료로 확장 패널을 만들고 P1·P2 를 한 번 채점

FROZEN.json (동결 기록, §6 에 해시 기재)
  {"pp": ["checkpoints/F5/<stem>.pt", ...5개],          # 폴드별 규칙이 F5 에 고른 구성의 시드 0–4
   "pp_name": "<회고 model_id>",
   "ridge_at": {"alpha": ...}, "gbm_at": {...},         # strict_baseline_params.json 의 F5 값
   "gbm_anchor": "LGB0",
   "dl": {"<이름>": ["checkpoints/F5_dl/<...>.pt", ...]} # 선택: 동결 저장한 딥 비교군
  }
절차의 근거와 고정 사항(평가 구간·지표·부트스트랩)은 프로토콜 §3–§5. 결과로 아무것도 바꾸지 않는다.
"""
import sys, json, copy
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).parent))
import dataset as D, data_prep as DP, protocol as PR, train as T, baselines_rt as B, eval_ext as E
from splits import make_folds

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE.parent
SEALED = ROOT / "data_sealed_kdca"
CUTOFF = pd.Timestamp("2026-01-12")
P1_END = pd.Timestamp("2026-08-24")
OUT = BASE / "results" / "prospective_cj"   # 사후 점검: P1 은 이미 열람한 구간
PROTO = "P1b_realtime"
SEG = lambda d: np.where(d <= P1_END, "P1", "P2")


# ------------------------------------------------------------ 확장 패널 (봉인 자료 사용)
def build_extended_panel():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bw", BASE / "data" / "build_weekly_kdca.py")
    bw = importlib.util.module_from_spec(spec); spec.loader.exec_module(bw)
    dev = pd.read_csv(BASE / "data" / "kdca" / "kdca_ili_dev.csv", dtype={"age_group": str}, parse_dates=["date"])
    sea = pd.read_csv(SEALED / "kdca_ili_sealed.csv", dtype={"age_group": str}, parse_dates=["date"])
    sea.loc[sea.age_group == "0", "age_group"] = "<1"
    k = pd.concat([dev, sea], ignore_index=True).sort_values(["age_group", "date"])
    dr = bw.flunet_dr(SEALED / "flunet_kor_full.csv")
    w_old = pd.read_csv(BASE / "data" / "processed" / "aged_data" / "kr_ili_0-6_daily.csv", parse_dates=["date"])
    w_new = pd.read_csv(BASE / "data" / "weather" / "asos108_daily_20251201_20261010.csv", parse_dates=["date"])
    wd = pd.concat([w_old[["date", "min_temp", "max_temp"]], w_new[["date", "min_temp", "max_temp"]]])
    wd = wd.drop_duplicates("date", keep="last")
    wd["wk"] = wd.date - pd.to_timedelta(wd.date.dt.dayofweek, unit="D")
    wx = wd.groupby("wk").agg(min_temp=("min_temp", "min"), max_temp=("max_temp", "max"))
    root = OUT / "_ext"; (root / "data" / "weekly").mkdir(parents=True, exist_ok=True)
    for a in D.AGE_GROUPS:
        g = k[k.age_group == a][["date", "ili"]].set_index("date").sort_index()
        g = g.join(dr, how="left").join(wx, how="left").reset_index()
        g.to_csv(root / "data" / "weekly" / f"kr_weekly_{a}.csv", index=False)
    old_base = DP.BASE; DP.BASE = root
    try:
        p = DP.build_panel()
    finally:
        DP.BASE = old_base
    path = OUT / "panel_ext.csv"; p.to_csv(path, index=False)
    return path


def use_panel(path):
    D.PANEL = Path(path); D._panel_cache = None


# ------------------------------------------------------------ 예측
def _folds():
    f5 = [f for f in make_folds(nested=True) if f.fold_id == "F5"][0]
    f6 = copy.deepcopy(f5); f6.test_season = 2026            # 학습·튜닝·보정 시즌은 F5 그대로
    return {"F5": f5, "F5_2026": f6}


def _fds(fold):
    lm = PR.lag_map_of(PROTO)
    return [(i, D.FoldData(fold, a, seq_len=16, max_h=4, lag_map=lm)) for i, a in enumerate(D.AGE_GROUPS)]


def predict_pp(ckpts, fold, name, splits=("cal", "test")):
    rows = []
    for ck in ckpts:
        z = torch.load(BASE / ck, map_location=T.DEVICE, weights_only=False)
        meta = z["meta"]; tc = T.TrainConfig(**meta["tcfg"])
        fds = _fds(fold) if tc.seq_len == 16 else [(i, D.FoldData(fold, a, seq_len=tc.seq_len, max_h=4,
                                                                   lag_map=PR.lag_map_of(PROTO)))
                                                   for i, a in enumerate(D.AGE_GROUPS)]
        model, _ = T.build_model(tc, meta["ablation"], z["n_emb"], z["feats"])
        model.load_state_dict(z["state"]); model.eval(); sc = z["scaler"]
        seed = int(ck.rsplit("__s", 1)[1].split(".")[0])
        for split in splits:
            for ai, fd in fds:
                for h in range(1, 5):
                    t, tau = fd.test_targets(h, split)
                    if len(t) == 0: continue
                    X = fd.window_at(t); A = np.full(len(X), ai, dtype=int)
                    Xt = torch.tensor(sc.tx(X, A), dtype=torch.float32).to(T.DEVICE)
                    At = torch.tensor(A, dtype=torch.long, device=T.DEVICE) if z["n_emb"] else None
                    with torch.no_grad():
                        p = model(T.patchify(Xt, tc.patch_len, tc.stride), At).cpu().numpy()
                    yp = np.clip(sc.inv_y(p, A, X)[:, h - 1], 0, tc.clip_mult * z["ymax"][fd.age])
                    rows += [dict(model=name, fold="F5", age_group=fd.age, horizon=h, target_idx=int(a_),
                                  split=split, date=pd.Timestamp(fd.dates[a_]), y_true=float(fd.y[a_]),
                                  y_pred=float(c), seed=seed) for a_, c in zip(tau, yp)]
    d = pd.DataFrame(rows)
    return d.groupby(["model", "fold", "age_group", "horizon", "split", "date"], as_index=False) \
            .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"), n_seed=("seed", "nunique"))


def predict_classical(fz, fold):
    rows = []
    for _, fd in _fds(fold):
        rows += B.regress(fd, "F5", "ridge", True, fz["ridge_at"], "Ridge-AT")
        rows += B.regress(fd, "F5", "lightgbm", True, fz["gbm_at"], "GBM-AT")
        rows += B.regress(fd, "F5", "lightgbm", True, B.LGB0, "GBM, anchored")
        rows += B.naive(fd, "F5", "persistence", 1) + B.naive(fd, "F5", "drift", 1)
    d = pd.DataFrame(rows)
    d["model"] = d.model.replace({"persistence": "Persistence", "drift": "Drift"})
    return d[["model", "fold", "age_group", "horizon", "split", "date", "y_true", "y_pred"]]


def all_preds(fz, fold):
    parts = [predict_pp(fz["pp"], fold, "PP-Former"), predict_classical(fz, fold)]
    for nm, cks in (fz.get("dl") or {}).items():
        parts.append(predict_pp(cks, fold, nm))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------ 채점
def ctx_f5():
    return {(k[0], k[1]): v for k, v in E._fold_ctx().items() if k[0] == "F5"}


def score(d, ctx):
    cal, te = d[d.split == "cal"], d[d.split == "test"].copy()
    keys = ["age_group", "horizon", "date"]
    common = te.groupby(keys).model.nunique()
    common = common[common == te.model.nunique()].index
    te = te.set_index(keys).loc[common].reset_index()
    te["seg"] = SEG(te.date)
    sd = np.array([ctx[("F5", a)]["sd"] for a in te.age_group]); thr = np.array([ctx[("F5", a)]["alarm"] for a in te.age_group])
    te["ae_z"] = (te.y_pred - te.y_true).abs() / sd; te["ae"] = (te.y_pred - te.y_true).abs()
    te["lab"] = te.y_true >= thr
    out, cells = [], []
    for m, g in te.groupby("model"):
        mult = E._fit_thr_mult(cal[cal.model == m].assign(fold="F5"), ctx)
        for s, gs in g.groupby("seg"):
            t_ = np.array([ctx[("F5", a)]["alarm"] for a in gs.age_group])
            al = gs.y_pred.values >= t_ * mult
            lab = gs.lab.values
            c = gs.groupby(["age_group", "horizon"]).ae_z.mean()
            cells.append(c.rename(m).to_frame().assign(seg=s))
            out.append(dict(model=m, seg=s, n=len(gs), sMAE=c.mean(), MAE=gs.ae.mean(), mult=mult,
                            n_alarm_events=int(lab.sum()),
                            recall=float((al & lab).sum() / lab.sum()) if lab.sum() else np.nan,
                            far=float((al & ~lab).sum() / max((~lab).sum(), 1)),
                            auc_cell=E._auc_within(gs.assign(fold="F5"), ctx) if lab.any() else np.nan))
    return pd.DataFrame(out), te


def block_bootstrap(te, a, b, seg, B_=2000, block=4, seed=0):
    """PP − 비교군 sMAE 차의 95% 구간: 타깃 주 단위 이동블록 부트스트랩 (프로토콜 §5)."""
    g = te[te.seg == seg]
    weeks = np.sort(g.date.unique()); n = len(weeks)
    if n < block: return (np.nan, np.nan)
    piv = g.pivot_table(index=["date", "age_group", "horizon"], columns="model", values="ae_z")[[a, b]].dropna()
    diff_w = (piv[a] - piv[b]).reset_index()
    rng = np.random.default_rng(seed); stats_ = []
    starts = np.arange(n - block + 1)
    for _ in range(B_):
        pick = np.concatenate([weeks[s:s + block] for s in rng.choice(starts, int(np.ceil(n / block)))])[:n]
        x = pd.concat([diff_w[diff_w.date == w] for w in pick])
        stats_.append(x.groupby(["age_group", "horizon"])[0].mean().mean())
    return tuple(np.percentile(stats_, [2.5, 97.5]))


def main(mode, frozen):
    fz = json.loads(Path(frozen).read_text()); OUT.mkdir(parents=True, exist_ok=True)
    folds = _folds(); ctx = ctx_f5()
    if mode == "check":                      # 봉인 자료를 쓰지 않는다
        d = all_preds(fz, folds["F5"])
        d.to_csv(OUT / "check_F5_dev_repredict.csv", index=False)
        print(d[d.split == "test"].groupby("model").size()); return
    assert mode == "score"
    use_panel(build_extended_panel())
    d = pd.concat([all_preds(fz, folds["F5"]), all_preds(fz, folds["F5_2026"]).query("split == 'test'")],
                  ignore_index=True)
    d = d[(d.split == "cal") | (d.date > CUTOFF)]
    d.to_csv(OUT / "preds_prospective.csv", index=False)
    S, te = score(d, ctx)
    S.to_csv(OUT / "prospective_scores.csv", index=False)
    rows = []
    for seg in sorted(te.seg.unique()):
        for b in sorted(set(te.model) - {"PP-Former"}):
            lo, hi = block_bootstrap(te, "PP-Former", b, seg)
            c = te[te.seg == seg].pivot_table(index=["age_group", "horizon"], columns="model", values="ae_z")
            rows.append(dict(seg=seg, comparator=b, delta=float((c["PP-Former"] - c[b]).mean()),
                             ci_lo=lo, ci_hi=hi, cells_pp_better=int((c["PP-Former"] < c[b]).sum()),
                             n_cells=int(c[["PP-Former", b]].dropna().shape[0])))
    T_ = pd.DataFrame(rows); T_.to_csv(OUT / "prospective_paired.csv", index=False)
    print(S.round(3).to_string()); print(T_.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
