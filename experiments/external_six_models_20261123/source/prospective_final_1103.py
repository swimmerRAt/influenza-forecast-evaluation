"""최종 PP-Former 동결 평가 채점 (docs/protocol_1103_final_freeze.md). 새 주간 자료를 받기 전에 작성·해시 기록.

사용
  python prospective_final_1103.py check
      새 자료 없이: 동결 파일로 개발 패널의 F5 테스트 점을 다시 예측해 저장된 회고 예측과 비교(재현성 점검).
  python prospective_final_1103.py score <확장 패널 CSV> <데이터 마감일 YYYY-MM-DD>
      확장 패널(개발 자료 + 새로 받은 주간, data_prep.build_panel 형식)로 한 번 채점. 결과는 results/prospective_final/.

동결 입력: results/FROZEN_FINAL_1103.json (PP 점예측·경보, 고전 비교군), results/FROZEN_FINAL_1103_stage2.json (동일 조건 PatchTST·DLinear).
채점 규칙(프로토콜 §4, 여기서 고정)
  · 대상: 시즌 2026–27의 타깃 주 ≥ 2026-10-12. 구간: holdout = 타깃 주(월요일 표기) ≤ 2026-11-02,
          prospective = 타깃 주 ≥ 2026-11-09(동결 시점 이후 시작한 보고 주).
  · 점예측: 변형×시드 균등 평균 × k(F5,h). 고전 비교군은 배율 없음.
  · 주지표 sMAE: (연령군, 호라이즌) 셀 MAE / F5 학습 ILI sd → 셀 평균. 평가점은 모든 모델이 예측한 (연령군, 호라이즌, 타깃 주).
  · 경보: 사건 = y ≥ F5 학습 q75(연령군별). 경보 = 점수 ≥ 배수 × q75. PP·동일 조건 딥 모델은 동결 배수, 고전 비교군은
          F5 보정 시즌에서 같은 이분 탐색으로 맞춘 배수(개발 자료만 사용, 결정적). 재현율·FAR·PPV(사건이 있을 때만).
  · 구간: 점예측 모델별 F5 보정 시즌 잔차의 셀(연령×호라이즌) 순위 규칙, 80·95% coverage와 WIS_z.
  · 차이 구간: 타깃 주 이동블록 부트스트랩(같은 주의 연령·호라이즌을 함께), 2000회, 시드 0, PP − 비교군.
    블록 길이는 구간의 주 수가 8 이상이면 4주, 미만이면 1주(4주 블록으로는 서로 다른 블록이 너무 적다). 사용한 블록을 함께 보고.
    (2026-11-04 시험 실행에서 4주 구간에 4주 블록이 퇴화 구간을 내는 것을 확인하고, 새 자료 개봉 전에 이 규칙을 정했다.)
  · 경보 FAR은 음성 주 수와 함께 보고한다(시즌 초반에는 음성 주가 적다).
  · 성공 기준 없음. 결과는 방향과 상관없이 보고. 재학습·재선택·재보정 금지.
"""
import sys, json, copy
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).parent))
import dataset as D, protocol as PR, train as T, baselines_rt as B, eval_ext as E, wis_eval as W
import dl_baselines as DB
from splits import make_folds

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
OUT = RES / "prospective_final"
PROTO = "P1b_realtime"
START, HOLD_END, PROSP_START = pd.Timestamp("2026-10-12"), pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-09")
PP = "PP-Former"


def folds():
    f5 = [f for f in make_folds(nested=True) if f.fold_id == "F5"][0]
    f6 = copy.deepcopy(f5); f6.test_season = 2026          # 학습·튜닝·보정은 F5 그대로
    return f5, f6


def fds_of(fold, seq_len=16):
    lm = PR.lag_map_of(PROTO)
    return [(i, D.FoldData(fold, a, seq_len=seq_len, max_h=4, lag_map=lm)) for i, a in enumerate(D.AGE_GROUPS)]


def _rows(fd, ai, split, fn, seed, name):
    out = []
    for h in range(1, 5):
        t, tau = fd.test_targets(h, split)
        if len(t) == 0: continue
        yp = fn(fd.window_at(t), np.full(len(t), ai, dtype=int), h)
        out += [dict(model=name, age_group=fd.age, horizon=h, split=split, date=pd.Timestamp(fd.dates[a]),
                     y_true=float(fd.y[a]), y_pred=float(c), seed=seed) for a, c in zip(tau, yp)]
    return out


def predict_pp_ckpts(ckpts, fold, name, splits):
    rows = []
    for ck in ckpts:
        z = torch.load(BASE / ck, map_location=T.DEVICE, weights_only=False)
        tc = T.TrainConfig(**z["meta"]["tcfg"])
        model, _ = T.build_model(tc, z["meta"]["ablation"], z["n_emb"], z["feats"])
        model.load_state_dict(z["state"]); model.eval(); sc = z["scaler"]
        seed = int(ck.rsplit("__s", 1)[1].split(".")[0]); var = ck.split("/")[-1].split("__")[0]

        def fn(X, A, h):
            Xt = torch.tensor(sc.tx(X, A), dtype=torch.float32).to(T.DEVICE)
            At = torch.tensor(A, dtype=torch.long, device=T.DEVICE) if z["n_emb"] else None
            with torch.no_grad():
                p = model(T.patchify(Xt, tc.patch_len, tc.stride), At).cpu().numpy()
            return np.clip(sc.inv_y(p, A, X)[:, h - 1], 0, tc.clip_mult * z["ymax"][fd.age])
        for split in splits:
            for ai, fd in fds_of(fold, tc.seq_len):
                rows += [dict(r, variant=var) for r in _rows(fd, ai, split, fn, seed, name)]
    return pd.DataFrame(rows)


def predict_dl_ckpts(ckpts, fold, name, splits):
    rows = []
    for ck in ckpts:
        z = torch.load(BASE / ck, map_location=DB.DEVICE, weights_only=False)
        tc = T.TrainConfig(**z["tcfg"])
        model = DB.ARCH[z["name"]](seq_len=tc.seq_len, pred_len=tc.pred_len, c_in=len(z["feats"])).to(DB.DEVICE)
        model.load_state_dict(z["state"]); model.eval(); sc = z["scaler"]
        seed = int(ck.rsplit("__s", 1)[1].split(".")[0]); var = ck.split("/")[-1].split("__")[0]

        def fn(X, A, h):
            Xt = torch.tensor(sc.tx(X, A), dtype=torch.float32).to(DB.DEVICE)
            with torch.no_grad():
                p = model(Xt).cpu().numpy()
            return np.clip(sc.inv_y(p, A, X)[:, h - 1], 0, tc.clip_mult * z["ymax"][fd.age])
        for split in splits:
            for ai, fd in fds_of(fold, tc.seq_len):
                rows += [dict(r, variant=var) for r in _rows(fd, ai, split, fn, seed, name)]
    return pd.DataFrame(rows)


def ens(d):
    """시드 평균 → 변형 평균(= 20개 균등 평균, 모든 변형이 5시드일 때)."""
    k = ["model", "age_group", "horizon", "split", "date"]
    v = d.groupby(k + ["variant"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    return v.groupby(k, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))


def predict_classical(fz, fold):
    rows = []
    for _, fd in fds_of(fold):
        rows += B.regress(fd, "F5", "ridge", True, fz["ridge_at"], "Ridge-AT")
        rows += B.regress(fd, "F5", "lightgbm", True, fz["gbm_at"], "GBM-AT")
        rows += B.regress(fd, "F5", "lightgbm", True, B.LGB0, "GBM, anchored")
        rows += B.naive(fd, "F5", "persistence", 1) + B.naive(fd, "F5", "drift", 1)
    d = pd.DataFrame(rows)
    d["model"] = d.model.replace({"persistence": "Persistence", "drift": "Drift"})
    d["date"] = pd.to_datetime(d.date)
    return d[["model", "age_group", "horizon", "split", "date", "y_true", "y_pred"]]


def all_preds(fold, splits=("cal", "test")):
    f1 = json.loads((RES / "FROZEN_FINAL_1103.json").read_text())
    f2 = json.loads((RES / "FROZEN_FINAL_1103_stage2.json").read_text())
    pts, alarms = [], []
    k = {int(h): v for h, v in f1["point"]["k_by_horizon"].items()}
    p = ens(predict_pp_ckpts(f1["point"]["ckpts"], fold, PP, splits)); p["y_pred"] *= p.horizon.map(k); pts.append(p)
    alarms.append((ens(predict_pp_ckpts(f1["alarm"]["ckpts"], fold, PP, splits)), f1["alarm"]["multiplier"]))
    for nm, spec in f2["models"].items():
        kk = {int(h): v for h, v in spec["k_by_horizon"].items()}
        q = ens(predict_dl_ckpts(spec["point_ckpts"], fold, nm, splits)); q["y_pred"] *= q.horizon.map(kk); pts.append(q)
        alarms.append((ens(predict_dl_ckpts(spec["alarm_ckpts"], fold, nm, splits)), spec["alarm_multiplier"]))
    c = predict_classical(f1["comparators"], fold); c = c[c.split.isin(splits)]
    pts.append(c)
    return pd.concat(pts, ignore_index=True), alarms, c


def ctx_f5():
    return {a: v for (f, a), v in E._fold_ctx().items() if f == "F5"}


def segment(d):
    return np.where(d <= HOLD_END, "holdout", np.where(d >= PROSP_START, "prospective", "freeze_week"))


def boot(te, other, B_=2000, block=None, seed=0):
    piv = te.pivot_table(index=["date", "age_group", "horizon"], columns="model", values="ae_z")[[PP, other]].dropna()
    dd = (piv[PP] - piv[other]).rename("d").reset_index()
    weeks = np.sort(dd.date.unique()); n = len(weeks)
    block = block or (4 if n >= 8 else 1)
    if n < 2: return (np.nan, np.nan, block)
    byw = {w: g for w, g in dd.groupby("date")}
    rng = np.random.default_rng(seed); st = np.arange(n - block + 1); out = []
    for _ in range(B_):
        pick = np.concatenate([weeks[s:s + block] for s in rng.choice(st, int(np.ceil(n / block)))])[:n]
        out.append(pd.concat([byw[w] for w in pick]).groupby(["age_group", "horizon"]).d.mean().mean())
    return (*np.percentile(out, [2.5, 97.5]), block)


def score(panel_path, cutoff):
    OUT.mkdir(parents=True, exist_ok=True)
    D.PANEL = Path(panel_path); D._panel_cache = None
    ctx = ctx_f5(); _, f6 = folds()
    cal_f5, _, _ = all_preds(folds()[0], splits=("cal",))
    test, alarms, classical = all_preds(f6, splits=("test",))
    test = test[(test.date >= START) & (test.date <= pd.Timestamp(cutoff))]
    keys = ["age_group", "horizon", "date"]
    common = test.groupby(keys).model.nunique(); common = common[common == test.model.nunique()].index
    te = test.set_index(keys).loc[common].reset_index()
    te["seg"] = segment(te.date)
    te["ae_z"] = (te.y_pred - te.y_true).abs() / te.age_group.map(lambda a: ctx[a]["sd"])
    te.to_csv(OUT / "preds_scored.csv", index=False)
    rows = []
    for seg in ("holdout", "prospective", "all"):
        g = te if seg == "all" else te[te.seg == seg]
        if g.empty: continue
        for m, x in g.groupby("model"):
            cells = x.groupby(["age_group", "horizon"]).ae_z.mean()
            r = dict(segment=seg, model=m, n=len(x), weeks=x.date.nunique(), sMAE=cells.mean(),
                     MAE=(x.y_pred - x.y_true).abs().mean())
            # 구간: F5 보정 시즌 잔차, 셀 규칙
            c = cal_f5[cal_f5.model == m]
            cov80, cov95, wis = [], [], []
            for (a, h), xx in x.groupby(["age_group", "horizon"]):
                res = (c[(c.age_group == a) & (c.horizon == h)].y_true - c[(c.age_group == a) & (c.horizon == h)].y_pred).abs().values
                if len(res) < 5: continue
                q = W.halfwidths(res); y = xx.y_true.values[:, None]; mu = xx.y_pred.values[:, None]
                lo, hi = mu - q[None, :], mu + q[None, :]; al = W.ALPHAS[None, :]
                IS = (hi - lo) + (2 / al) * (lo - y) * (y < lo) + (2 / al) * (y - hi) * (y > hi)
                wis += list(((0.5 * np.abs(y[:, 0] - mu[:, 0]) + (al / 2 * IS).sum(1)) / (len(W.ALPHAS) + 0.5)) / ctx[a]["sd"])
                for lv, lst in ((0.8, cov80), (0.95, cov95)):
                    j = int(np.argmin(np.abs(W.LEVELS - lv)))
                    lst += list(((y[:, 0] >= lo[:, j]) & (y[:, 0] <= hi[:, j])).astype(float))
            r.update(cov80=np.mean(cov80) if cov80 else np.nan, cov95=np.mean(cov95) if cov95 else np.nan,
                     wis_z=np.mean(wis) if wis else np.nan)
            rows.append(r)
    S = pd.DataFrame(rows)
    # 경보
    arows = []
    thr = lambda a: ctx[a]["alarm"]
    sources = [(al.assign(model=al.model.iloc[0]), mult) for al, mult in alarms]
    cal_cls = classical[classical.split == "cal"] if "cal" in classical.split.unique() else None
    for al, mult in sources:
        x = al[(al.split == "test") & (al.date >= START) & (al.date <= pd.Timestamp(cutoff))]
        x = x.set_index(keys).loc[x.set_index(keys).index.intersection(common)].reset_index()
        arows += _alarm_rows(x, mult, thr, al.model.iloc[0] + " (alarm ensemble)")
    for m in classical.model.unique():
        c = cal_f5[cal_f5.model == m].assign(fold="F5")
        mult = E._fit_thr_mult(c, {("F5", a): v for a, v in ctx.items()})
        arows += _alarm_rows(te[te.model == m], mult, thr, m)
    A = pd.DataFrame(arows)
    P = []
    for seg in ("holdout", "prospective", "all"):
        g = te if seg == "all" else te[te.seg == seg]
        if g.date.nunique() < 2: continue
        for b in sorted(set(g.model) - {PP}):
            lo, hi, blk = boot(g, b)
            c = g.pivot_table(index=["age_group", "horizon"], columns="model", values="ae_z")
            P.append(dict(segment=seg, comparator=b, delta=float((c[PP] - c[b]).mean()), ci_lo=lo, ci_hi=hi, block_weeks=blk,
                          cells_pp_better=int((c[PP] < c[b]).sum()), n_cells=int(c[[PP, b]].dropna().shape[0])))
    P = pd.DataFrame(P)
    for nm, x in (("scores", S), ("alarms", A), ("paired", P)):
        x.assign(data_cutoff=cutoff).to_csv(OUT / f"prospective_final_{nm}.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False)); print(A.round(3).to_string(index=False)); print(P.round(3).to_string(index=False))


def _alarm_rows(x, mult, thr, name):
    out = []
    x = x.assign(seg=segment(x.date))
    for seg in ("holdout", "prospective", "all"):
        g = x if seg == "all" else x[x.seg == seg]
        if g.empty: continue
        t = g.age_group.map(thr).values; lab = g.y_true.values >= t; al = g.y_pred.values >= mult * t
        out.append(dict(segment=seg, model=name, multiplier=mult, n=len(g), events=int(lab.sum()), negatives=int((~lab).sum()),
                        recall=(al & lab).sum() / lab.sum() if lab.any() else np.nan,
                        far=(al & ~lab).sum() / max((~lab).sum(), 1),
                        ppv=(al & lab).sum() / al.sum() if al.any() else np.nan))
    return out


def check():
    """새 자료 없이: F5 테스트 점(개발 패널)을 동결 파일로 재예측해 저장된 시드별 예측과 비교."""
    OUT.mkdir(parents=True, exist_ok=True)
    f5, _ = folds()
    f1 = json.loads((RES / "FROZEN_FINAL_1103.json").read_text())
    f2 = json.loads((RES / "FROZEN_FINAL_1103_stage2.json").read_text())
    rep = []
    stored = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("preds_losszoo_P1b_realtime_s2_cj_A1_hb*.csv"))])
    stored = stored[(stored.fold == "F5") & (stored.split == "test") & (stored.family == "peakaware_cj_A1")]
    stored["date"] = pd.to_datetime(stored.date, format="mixed").dt.normalize()
    for cond, cks in (("C_pinball75", f1["point"]["ckpts"][:5]), ("weight_hi_L0.4", f1["alarm"]["ckpts"][:5])):
        assert all(f"__{cond}__" in c for c in cks)
        sel = predict_pp_ckpts(cks, f5, PP, ("test",))
        s = stored[stored.condition == cond]
        m = sel.merge(s, on=["age_group", "horizon", "date", "seed"], suffixes=("", "_st"))
        rep.append(dict(model=f"PP cj_A1 {cond}", n=len(m), max_abs_diff=float((m.y_pred - m.y_pred_st).abs().max())))
    for nm, spec in f2["models"].items():
        q = predict_dl_ckpts(spec["point_ckpts"][:5], f5, nm, ("test",))
        fam = spec["family"]
        s = pd.read_csv(RES / f"preds_m69_P1b_realtime_{fam}_A1_C_pinball75.csv")
        s = s[(s.fold == "F5") & (s.split == "test")]; s["date"] = pd.to_datetime(s.date, format="mixed").dt.normalize()
        m = q.merge(s, on=["age_group", "horizon", "date", "seed"], suffixes=("", "_st"))
        rep.append(dict(model=f"{nm} A1 C_pinball75", n=len(m), max_abs_diff=float((m.y_pred - m.y_pred_st).abs().max())))
    R = pd.DataFrame(rep); R.to_csv(OUT / "check_F5_dev_repredict.csv", index=False); print(R.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        score(sys.argv[2], sys.argv[3])
