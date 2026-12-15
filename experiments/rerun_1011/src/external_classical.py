"""외부 18개국 복제에 **튜닝된 앵커 ridge / 앵커 LightGBM** 추가 (리뷰 대응, 2026-09-26).

왜 필요한가
  논문의 주장은 "한국 패널에서 PP-Former가 튜닝된 앵커 ridge·GBM과 대등"이다.
  그런데 외부 복제(external_pa.py, Table VIII)는 PP-Former를 LSTM·DLinear와만 비교했다.
  리뷰어는 "외부 복제가 주장 자체를 검정하지 않는다"고 지적할 것이다.

설계 — external_pa.run_country 와 **완전히 같은 조건**
  국가·분할  : country_frames() 그대로. test=마지막 시즌, cal=그 앞, tune(val)=그 앞, 나머지 train
  프로토콜   : P1b (ILI 1주·검출률 1주 지연) → EXT_DR_LAG=1 을 import 전에 강제
  결측 대체  : **학습 시즌만의** 중앙값 (experiment_log '외부 복제의 결측 대체 중앙값 누수')
  입력       : 같은 윈도우(L=16 × 11 피처)를 평탄화. 외부 코퍼스엔 기온이 없다.
  앵커       : y(t+h) − (원점에서 알려진 마지막 ILI = 시프트된 ili 열의 마지막 값)
  클리핑     : [0, 2·max(y_train)] — external_pa 와 동일
  지표       : mae_z, rec_mfar(보정 시즌에서 FAR=0.15 정합), auc, high_bias_z, pte — 같은 코드

튜닝 (한국 tune_baselines.py 와 같은 방식·같은 탐색공간)
  Optuna TPE(seed=0) 30 trials, 목적함수 = tune(val) 시즌 MAE (호라이즌 전체),
  **train 만으로 적합**해 val 을 예측. 국가(=폴드)마다 따로 고른다. test·cal 시즌은 보지 않는다.
  확정 후 한국 regress()와 같이 train+val 로 재적합 → cal·test 예측. cal 은 적합에 쓰지 않는다.

민감도 (보조)
  *_krparams : 한국에서 고른 파라미터(baseline_tuned_params.json)를 그대로 이식
  *_trfit    : 튜닝 파라미터로 train 만 적합 (DL 모델이 val 을 조기종료에만 쓰는 것과 대칭)

자원: CPU 전용. 프로세스 ≤ 8, 모델 내부 스레드 1 (공유 서버).
사용: python3 src/external_classical.py [workers]   → 적합 + 검정
      python3 src/external_classical.py stats        → 검정만 다시
"""
import os
os.environ["EXT_DR_LAG"] = "1"                 # P1b — external_val import 전에 고정해야 한다
os.environ["CUDA_VISIBLE_DEVICES"] = ""        # GPU 사용 금지 (학습 중)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
import external_val as EV
from external_val import country_frames, build, windows, FEATS, L, H, TARGET_FAR
from tune_baselines import _space, N_TRIALS
from train import RES

assert EV._DR_LAG == 1 and EV.LAGS["detection_rate"] == 1, "P1b 지연이 아니다"
KR = json.loads((RES / "baseline_tuned_params.json").read_text())
OUT = RES / "external_classical_p1b.csv"
TESTS = RES / "external_classical_tests_p1b.csv"
PRIMARY = ("ridge_anchor_tuned", "lightgbm_anchor_tuned")


def _model(kind, params):
    from sklearn.linear_model import Ridge
    import lightgbm as lgb
    if kind == "ridge":
        return Ridge(**params)
    return lgb.LGBMRegressor(verbose=-1, random_state=0, n_jobs=1, **params)


def _fit_predict(kind, params, Xtr, Atr, Ytr, Xs, As, clip_hi):
    """호라이즌별 앵커 잔차 모델 → 여러 예측 집합 Xs 에 대한 (n, H) 예측."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr); Xtr_s = sc.transform(Xtr)
    Xs_s = [sc.transform(X) for X in Xs]
    outs = [np.zeros((len(X), H)) for X in Xs]
    for h in range(H):
        m = _model(kind, params).fit(Xtr_s, Ytr[:, h] - Atr)
        for o, X, A in zip(outs, Xs_s, As):
            o[:, h] = m.predict(X) + A
    return [np.clip(o, 0, clip_hi) for o in outs]


def _tune(kind, Xtr, Atr, Ytr, Xva, Ava, Yva, clip_hi):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def obj(trial):
        (pv,) = _fit_predict(kind, _space(trial, kind), Xtr, Atr, Ytr, [Xva], [Ava], clip_hi)
        return float(np.abs(pv - Yva).mean())
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(obj, n_trials=N_TRIALS, show_progress_bar=False)
    return st.best_params, st.best_value


def _metrics(country, name, te_s, pc, Yc, pt, Yt_, alarm_thr, high_thr, sd_c, extra):
    """external_pa.run_country 의 지표 블록과 동일."""
    from sklearn.metrics import roc_auc_score
    lab_c = (Yc >= alarm_thr).ravel(); pc_f = pc.ravel()
    lo_m, hi_m = 0.2, 5.0
    for _ in range(40):
        mid = 0.5 * (lo_m + hi_m)
        far = ((pc_f >= alarm_thr * mid) & ~lab_c).sum() / max((~lab_c).sum(), 1)
        lo_m, hi_m = (mid, hi_m) if far > TARGET_FAR else (lo_m, mid)
    tm = 0.5 * (lo_m + hi_m)
    rows = []
    for h in range(1, H + 1):
        yt, yp = Yt_[:, h - 1], pt[:, h - 1]
        lab = yt >= alarm_thr; m = yt >= high_thr
        r = dict(country=country, model=name, condition="baseline", seed=0, horizon=h,
                 n=len(yt), season=int(te_s),
                 mae=float(np.mean(np.abs(yp - yt))),
                 mae_z=float(np.mean(np.abs(yp - yt)) / sd_c),
                 high_bias_z=float(np.mean(yp[m] - yt[m]) / sd_c) if m.any() else np.nan,
                 pte=float(abs(np.argmax(yp) - np.argmax(yt))), thr_mult=float(tm))
        if lab.std() > 0:
            r["auc"] = float(roc_auc_score(lab, yp))
            for tag, a in (("fix", yp >= alarm_thr), ("mfar", yp >= alarm_thr * tm)):
                tp = int((lab & a).sum()); fp = int((~lab & a).sum())
                fn_ = int((lab & ~a).sum()); tn = int((~lab & ~a).sum())
                r[f"rec_{tag}"] = tp / max(tp + fn_, 1)
                r[f"far_{tag}"] = fp / max(fp + tn, 1)
        r.update(extra)
        rows.append(r)
    return rows


def run_country(args):
    country, g, seasons = args
    t0 = time.time()
    # ---- 분할·대체·윈도우: external_pa.run_country 와 한 줄씩 같다
    te_s, cal_s, va_s = seasons[-1], seasons[-2], seasons[-3]
    tr_s = set(seasons[:-3]) | {s for s in g.season.unique() if s not in seasons and s < va_s}
    if not tr_s:
        return [], f"{country}: train 시즌 없음"
    X, y, ok, season = build(g)
    tr_mask = ok & np.isin(season, list(tr_s))
    med = np.nanmedian(X[tr_mask], 0) if tr_mask.any() else np.nanmedian(X[ok], 0)
    X = np.where(np.isfinite(X), X, np.where(np.isfinite(med), med, 0.0)[None, :])
    W = {k: windows(X, y, ok, season, p) for k, p in
         [("train", tr_s), ("val", {va_s}), ("cal", {cal_s}), ("test", {te_s})]}
    if any(W[k] is None for k in W):
        return [], f"{country}: 빈 분할"
    ytr = y[tr_mask]
    if len(ytr) < 30 or len(W["train"][0]) < 15:
        return [], f"{country}: 학습 표본 부족"
    high_thr, alarm_thr = np.quantile(ytr, 0.90), np.quantile(ytr, 0.75)
    sd_c = float(np.std(ytr)) + 1e-8
    clip_hi = 2 * np.nanmax(ytr)

    D = {}
    for k, (o, Xw, Y) in W.items():
        D[k] = (Xw.reshape(len(Xw), -1), Xw[:, -1, 0], Y)   # 평탄화 입력, 앵커, 목표
    Xtr, Atr, Ytr = D["train"]; Xva, Ava, Yva = D["val"]
    Xtv = np.concatenate([Xtr, Xva]); Atv = np.concatenate([Atr, Ava])
    Ytv = np.concatenate([Ytr, Yva])
    Xs, As = [D["cal"][0], D["test"][0]], [D["cal"][1], D["test"][1]]
    Yc, Yt_ = D["cal"][2], D["test"][2]

    rows, log = [], []
    for kind in ("ridge", "lightgbm"):
        base = f"{kind}_anchor"
        params, vmae = _tune(kind, Xtr, Atr, Ytr, Xva, Ava, Yva, clip_hi)
        kr = KR[f"{base}_tuned"]["params"]
        specs = [(f"{base}_tuned", params, Xtv, Atv, Ytv),
                 (f"{base}_trfit", params, Xtr, Atr, Ytr),
                 (f"{base}_krparams", kr, Xtv, Atv, Ytv)]
        for name, pr, Xf, Af, Yf in specs:
            pc, pt = _fit_predict(kind, pr, Xf, Af, Yf, Xs, As, clip_hi)
            rows += _metrics(country, name, te_s, pc, Yc, pt, Yt_, alarm_thr, high_thr, sd_c,
                             dict(val_mae=vmae if name != f"{base}_krparams" else np.nan,
                                  params=json.dumps(pr), n_train=len(Xf)))
        log.append(f"{kind}: val_mae={vmae:.3f} {json.dumps(params)}")
    return rows, f"{country:12s} n_tr={len(Xtr)} n_va={len(Xva)} ({time.time()-t0:.0f}s) " \
                 + " | ".join(log)


def main(workers=8):
    frames = country_frames()
    print(f"대상 국가 {len(frames)}개, EXT_DR_LAG={EV._DR_LAG}, workers={workers}", flush=True)
    jobs = [(c, g, s) for c, (g, s) in frames.items()]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(min(workers, 8)) as ex:
        for rows, msg in ex.map(run_country, jobs):
            out += rows
            print("  " + msg, flush=True)
    d = pd.DataFrame(out)
    d.to_csv(OUT, index=False)
    u = d.groupby(["model", "country"])[["mae_z", "rec_mfar", "auc"]].mean()
    print(u.groupby("model").mean().round(4).to_string())
    print(f"저장 → {OUT.name} ({len(d)} rows, 국가 {d.country.nunique()}개, "
          f"{time.time()-t0:.0f}s)", flush=True)
    return d


# ------------------------------------------------------------ 국가 단위 검정
def _country_table(d):
    """국가별 요약. abs_high_bias_z 는 기존 검정 파일과 같은 정의(국가 평균의 절댓값),
    abs_bias_tbl 은 논문 Table VIII 의 |Bias| 정의(행별 절댓값의 국가 평균)."""
    mets = ["mae_z", "rec_mfar", "auc", "high_bias_z", "pte"]
    d = d.assign(abs_bias_row=d.high_bias_z.abs())
    u = d.groupby(["model", "condition", "country"])[mets + ["abs_bias_row"]].mean().reset_index()
    u["abs_high_bias_z"] = u.high_bias_z.abs()
    return u.rename(columns={"abs_bias_row": "abs_bias_tbl"})


def stats():
    from scipy import stats as st
    from stats_infer import holm
    dl = pd.read_csv(RES / "external_pa_p1b_all.csv")
    refs = [("peakaware_pre", "A_mse", dl, "external_pa_p1b_all.csv"),
            # 보조 기준: 사전학습 없는 PP-Former(구조만), 진폭증강판(표 첫 행)
            ("peakaware", "A_mse", dl, "external_pa_p1b_all.csv"),
            ("peakaware_pre_amp", "A_mse", dl, "external_pa_p1b_all.csv")]
    # 새 구성(peakaware_d3_nocross) 외부 예측이 있으면 함께 검정
    for f in sorted(RES.glob("external_pa*nocross*.csv")):
        if "tests" in f.name:
            continue
        x = pd.read_csv(f)
        for (m, c) in x[x.model.str.endswith("_pre")][["model", "condition"]].drop_duplicates() \
                .itertuples(index=False):
            refs.append((m, c, x, f.name))
    cl = pd.read_csv(OUT)
    ucl = _country_table(cl)
    mets = ["mae_z", "rec_mfar", "auc", "abs_high_bias_z", "abs_bias_tbl", "high_bias_z", "pte"]
    lower = {"mae_z": True, "rec_mfar": False, "auc": False, "pte": True,
             "abs_high_bias_z": True, "abs_bias_tbl": True, "high_bias_z": True}
    # 기존 DL 검정 p값 (Holm 결합 family 계산용)
    old = pd.read_csv(RES / "external_pa_tests_p1b_all.csv")
    rows = []
    for rm, rc, src, fname in refs:
        ud = _country_table(src)
        o = ud[(ud.model == rm) & (ud.condition == rc)].set_index("country")
        for m, g in ucl.groupby("model"):
            x = g.set_index("country")
            idx = o.index.intersection(x.index)
            for met in mets:
                diff = (o.loc[idx, met] - x.loc[idx, met]).dropna()
                n = len(diff)
                if n < 3 or diff.std(ddof=1) == 0:
                    continue
                t, p = st.ttest_1samp(diff, 0.0)
                hw = st.sem(diff) * st.t.ppf(0.975, n - 1)
                rng = np.random.default_rng(0)
                draws = np.array([rng.choice(diff.values, n, replace=True).mean()
                                  for _ in range(10000)])
                better = (diff < 0) if lower[met] else (diff > 0)
                rows.append(dict(reference=f"{rm} / {rc}", ref_file=fname,
                                 comparator=f"{m} / baseline",
                                 family="primary" if m in PRIMARY else "sensitivity",
                                 metric=met, n_country=n,
                                 ours=float(o.loc[idx, met].mean()),
                                 other=float(x.loc[idx, met].mean()),
                                 delta=float(diff.mean()), lo=float(diff.mean() - hw),
                                 hi=float(diff.mean() + hw), p=float(p),
                                 boot_lo=float(np.percentile(draws, 2.5)),
                                 boot_hi=float(np.percentile(draws, 97.5)),
                                 countries_ours_better=f"{int(better.sum())}/{n}"))
    R = pd.DataFrame(rows)
    # Holm: (기준, family, 지표) 안에서
    R["p_holm"] = np.nan
    for _, g in R.groupby(["reference", "ref_file", "family", "metric"]):
        R.loc[g.index, "p_holm"] = holm(g["p"].fillna(1.0).values)
    # 결합 Holm: 논문 기준(peakaware_pre/A_mse)에서 기존 DL 비교 7개 + 주 비교 2개 = 9개
    R["p_holm_joint9"] = np.nan
    for met in R.metric.unique():
        sel = ((R.reference == "peakaware_pre / A_mse") & (R.ref_file == "external_pa_p1b_all.csv")
               & (R.family == "primary") & (R.metric == met))
        op = old[old.metric == met]["p"].fillna(1.0).values
        if sel.sum() == 0 or len(op) == 0:
            continue
        allp = np.concatenate([R.loc[sel, "p"].fillna(1.0).values, op])
        R.loc[sel, "p_holm_joint9"] = holm(allp)[:sel.sum()]
    R.to_csv(TESTS, index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    ud = _country_table(dl)
    allu = pd.concat([ud, ucl])
    print("=== 18개국 평균 (국가 단위) ===")
    print(allu.groupby(["model", "condition"])[["mae_z", "rec_mfar", "auc", "abs_bias_tbl",
                                                "abs_high_bias_z"]].mean().round(4).to_string())
    print("\n=== 기준 − 고전 모델 (국가 단위 대응검정) ===")
    print(R[R.metric.isin(["mae_z", "rec_mfar", "auc", "abs_bias_tbl"])]
          [["reference", "comparator", "metric", "n_country", "ours", "other", "delta", "p",
            "p_holm", "p_holm_joint9", "countries_ours_better"]].round(4).to_string(index=False))
    print(f"저장 → {TESTS.name}")
    return R


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
        stats()
