"""시계열 파운데이션 모델 zero-shot 비교 (P1b_realtime; 미세조정 없음).

모델
  chronos_bolt  amazon/chronos-bolt-base          (chronos-forecasting, .venv_fm)
  moirai        Salesforce/moirai-1.1-R-base      (uni2ts, .venv_fm_moirai)
각 모델은 의존성이 충돌하므로 전용 venv에서 `predict` 단계를 따로 돌리고,
`eval` 단계는 시스템 파이썬(rank_p1b와 같은 환경)에서 돌린다.

프로토콜 (baselines_rt.naive 의 persistence 와 같은 행 열거)
  · 행: FoldData(fold, age, seq_len=16, lag_map=P1b).test_targets(h, split) — 기준선과 1:1.
  · 원점 t 에서 마지막 발표 주 last = t − d (d = ILI 발표 지연 = 1).
  · 입력: 해당 연령군 ILI 단변량 y[0..last] 만. last 이후(예측 대상 주 포함)는 절대 넣지 않는다.
  · 예측 단계: h + d (h=1..4 → last 기준 2..5주 앞). 중앙값을 y_pred, 0에서 절단.
  · 입력은 (연령군, last)에만 의존하므로 폴드 간 중복 예측을 한 번으로 합친다.

문맥(condition)
  zeroshot       전 발표 이력, 달력 격자 유지 + 결측(COVID 억제기 등)은 NaN으로 두고
                 모델 자체 결측 처리에 맡긴다 (Chronos-Bolt: 결측 마스크,
                 Moirai: observed 마스크). ← 주 결과
  zeroshot_drop  전 발표 이력에서 결측 주를 제거해 이어붙임 (SARIMA 기준선과 같은 방식)
  zeroshot_L16   마지막 16주만 (PP-Former lookback과 같은 길이)

실행
  .venv_fm/bin/python         src/fm_zeroshot.py predict chronos_bolt
  .venv_fm_moirai/bin/python  src/fm_zeroshot.py predict moirai
  python3 src/fm_zeroshot.py check     # persistence 재현 점검
  python3 src/fm_zeroshot.py eval      # 병합 + 비교표
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FoldData, AGE_GROUPS, MAX_H, load_panel
from splits import make_folds
import protocol as P

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
PARTS = RES / "_fm_parts"
PROTO = "P1b_realtime"
SPLITS = ("val", "cal", "test")
D = P.PROTOCOLS[PROTO]["ili"]
STEPS = MAX_H + D                       # 5
CONDS = ("zeroshot", "zeroshot_drop", "zeroshot_L16")
CKPT = {"chronos_bolt": "amazon/chronos-bolt-base",
        "moirai": "Salesforce/moirai-1.1-R-base"}
KEYS = ["family", "condition", "fold", "age_group", "horizon", "target_idx", "split"]
LOG = RES / "log_fm_zeroshot.txt"


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


# ------------------------------------------------------------------ 행 열거
def enumerate_rows():
    rows = []
    for fold in make_folds(nested=True):
        for age in AGE_GROUPS:
            fd = FoldData(fold, age, seq_len=16, lag_map=P.lag_map_of(PROTO))
            for split in SPLITS:
                for h in range(1, MAX_H + 1):
                    t, tau = fd.test_targets(h, split)
                    for ti, a in zip(t, tau):
                        rows.append(dict(fold=fold.fold_id, age_group=age, horizon=h,
                                         target_idx=int(a), split=split,
                                         date=pd.Timestamp(fd.dates[a]), y_true=float(fd.y[a]),
                                         last=int(ti - D)))
    return pd.DataFrame(rows)


def series_by_age():
    """연령군별 달력 격자 ILI. 패널이 COVID 억제기 등을 NaN으로 둔다(data_prep)."""
    d = load_panel()
    return {a: d[d.age_group == a].sort_values("date")["ili"].to_numpy(float) for a in AGE_GROUPS}


def context(y, last, cond):
    x = y[: last + 1].copy()                               # 발표된 것까지만
    if cond == "zeroshot":
        i = np.flatnonzero(np.isfinite(x))
        x = x[i[0]:]                                       # 선행 NaN만 제거, 내부 NaN 유지
    elif cond == "zeroshot_drop":
        x = x[np.isfinite(x)]
    elif cond == "zeroshot_L16":
        x = x[-16:]
        x = x[np.isfinite(x)]                              # 원점 입력창 valid라 보통 결측 없음
    assert np.isfinite(x[-1]), "마지막 발표 주는 관측이어야 한다"
    return x.astype(np.float32)


# ------------------------------------------------------------------ 예측기
def make_predictor(model):
    if model == "last":
        return lambda ctxs: np.stack([np.full(STEPS, c[-1]) for c in ctxs])
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(0)
    if model == "chronos_bolt":
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained(CKPT[model], device_map="cpu",
                                                   torch_dtype=torch.float32)

        def f(ctxs):
            out = []
            for i in range(0, len(ctxs), 256):
                q, _ = pipe.predict_quantiles([torch.tensor(c) for c in ctxs[i:i + 256]],
                                              prediction_length=STEPS, quantile_levels=[0.5])
                out.append(q[:, :, 0].numpy())
            return np.concatenate(out)
        return f
    if model == "moirai":
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        mod = MoiraiModule.from_pretrained(CKPT[model])

        def f(ctxs):
            L = max(len(c) for c in ctxs)
            fc = MoiraiForecast(module=mod, prediction_length=STEPS, context_length=L,
                                patch_size=32 if L >= 32 else 8, num_samples=200, target_dim=1,
                                feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
            out = []
            for i in range(0, len(ctxs), 128):
                cs = ctxs[i:i + 128]
                x = np.zeros((len(cs), L, 1), np.float32)
                obs = np.zeros((len(cs), L, 1), bool)
                pad = np.ones((len(cs), L), bool)
                for j, c in enumerate(cs):
                    n = len(c)
                    x[j, L - n:, 0] = np.nan_to_num(c)
                    obs[j, L - n:, 0] = np.isfinite(c)
                    pad[j, L - n:] = False
                torch.manual_seed(0)
                with torch.no_grad():
                    s = fc(past_target=torch.tensor(x), past_observed_target=torch.tensor(obs),
                           past_is_pad=torch.tensor(pad))
                out.append(s.median(dim=1).values.numpy())
            return np.concatenate(out)
        return f
    raise ValueError(model)


def predict(model, conds=CONDS):
    t0 = time.time()
    rows = enumerate_rows()
    ys = series_by_age()
    fn = make_predictor(model)
    tl = time.time() - t0
    parts = []
    for cond in conds:
        t1 = time.time()
        u = rows[["age_group", "last"]].drop_duplicates().reset_index(drop=True)
        ctxs = [context(ys[a], l, cond) for a, l in zip(u.age_group, u["last"])]
        fc = fn(ctxs)                                          # (n, STEPS)
        key = {(a, l): k for k, (a, l) in enumerate(zip(u.age_group, u["last"]))}
        k = np.array([key[(a, l)] for a, l in zip(rows.age_group, rows["last"])])
        yp = fc[k, rows.horizon.to_numpy() + D - 1]
        r = rows.copy()
        r["y_pred"] = np.clip(np.where(np.isfinite(yp), yp, np.nan), 0, None)
        r["family"], r["condition"], r["seed"], r["protocol"] = model, cond, 0, PROTO
        r["model"] = model
        parts.append(r)
        clen = np.array([len(c) for c in ctxs])
        log(f"[{model}/{cond}] 고유 입력 {len(ctxs)}개, 문맥 길이 {clen.min()}–{clen.max()} "
            f"(내부 NaN {sum(int(np.isnan(c).sum()) > 0 for c in ctxs)}개), "
            f"{time.time()-t1:.1f}s, NaN 예측 {int(np.isnan(yp).sum())}")
    out = pd.concat(parts, ignore_index=True)
    PARTS.mkdir(exist_ok=True)
    out.to_csv(PARTS / f"preds_{model}.csv", index=False)
    log(f"[{model}] 저장 {len(out)} rows, 모델 로드 {tl:.1f}s, 총 {time.time()-t0:.1f}s")


# ------------------------------------------------------------------ 점검
def check():
    rows = enumerate_rows()
    ys = series_by_age()
    fn = make_predictor("last")
    u = rows[["age_group", "last"]].drop_duplicates().reset_index(drop=True)
    fc = fn([context(ys[a], l, "zeroshot") for a, l in zip(u.age_group, u["last"])])
    key = {(a, l): k for k, (a, l) in enumerate(zip(u.age_group, u["last"]))}
    k = np.array([key[(a, l)] for a, l in zip(rows.age_group, rows["last"])])
    rows["y_pred"] = np.clip(fc[k, rows.horizon.to_numpy() + D - 1], 0, None)
    b = pd.read_csv(RES / f"preds_baselines_{PROTO}.csv")
    b = b[b.model == "persistence"]
    k2 = ["fold", "age_group", "horizon", "target_idx", "split"]
    r = rows[rows.split.isin(["cal", "test"])]
    m = r.merge(b[k2 + ["y_true", "y_pred"]], on=k2, how="outer", suffixes=("", "_b"),
                indicator=True)
    log("=== persistence 재현 점검 (cal+test)")
    log(m._merge.value_counts().to_string())
    both = m[m._merge == "both"]
    log(f"  행 수: 우리 {len(r)} / 기준선 {len(b)} / 일치 {len(both)}")
    log(f"  max|y_true 차| = {np.abs(both.y_true - both.y_true_b).max():.2e}, "
        f"max|y_pred 차| = {np.abs(both.y_pred - both.y_pred_b).max():.2e}")
    for s in ("cal", "test"):
        g = both[both.split == s]
        log(f"  {s}: MAE 우리 {np.abs(g.y_pred-g.y_true).mean():.5f} vs "
            f"기준선 {np.abs(g.y_pred_b-g.y_true_b).mean():.5f}")


# ------------------------------------------------------------------ 평가
COMP = {"peakaware_d3_amp / valsel@ens5": "PP-Former (final)",
        "peakaware_drop3 / valsel@ens5": "PP-Former + drop0.3",
        "ridge_anchor_tuned / baseline": "Ridge anchored tuned",
        "lightgbm_anchor_tuned / baseline": "LightGBM anchored tuned",
        "persistence / baseline": "Persistence",
        "colagnn / valsel@ens3": "Cola-GNN",
        "lstm / valsel@ens5": "LSTM"}
OURS = "peakaware_d3_amp / valsel@ens5"
RIDGE = "ridge_anchor_tuned / baseline"


def evaluate():
    from scipy import stats
    import rank_p1b as R
    fm = pd.concat([pd.read_csv(PARTS / f"preds_{m}.csv") for m in CKPT], ignore_index=True)
    fm["date"] = R._dates(fm.date)
    cols = ["model", "fold", "age_group", "horizon", "target_idx", "split", "date",
            "y_true", "y_pred", "seed", "family", "condition", "protocol"]
    fm[cols].to_csv(RES / f"preds_fm_{PROTO}.csv", index=False)
    log(f"병합 → preds_fm_{PROTO}.csv ({len(fm)} rows): "
        + ", ".join(f"{k}={v}" for k, v in fm.groupby(["family", "condition"]).size().items()))

    out, pick, ctx = R.build(PROTO)
    fm = fm[fm.split.isin(["cal", "test"])].copy()
    fm["model_id"] = fm.family + " / " + fm.condition
    fm_ids = sorted(fm.model_id.unique())
    allm = pd.concat([out, fm[KEYS + ["date", "y_true", "y_pred", "model_id"]]], ignore_index=True)
    cell = ["fold", "age_group", "horizon", "date"]

    def common_te(d):
        te = d[d.split == "test"]
        te = te[te.model_id.isin(R._full_season_models(te))]
        cnt = te.groupby(cell).model_id.nunique()
        keep = cnt[cnt == te.model_id.nunique()].index
        te = te.set_index(cell).loc[keep].reset_index()
        te = te.assign(ae=(te.y_pred - te.y_true).abs())
        te["ae_z"] = R._aez(te, ctx)
        return te

    te0 = common_te(out)
    te = common_te(allm)
    n0 = len(te0) // te0.model_id.nunique(); n1 = len(te) // te.model_id.nunique()
    log(f"공통 평가점: FM 제외 {n0} / FM 포함 {n1} (모델 {te.model_id.nunique()}개)")
    # FM 포함 여부로 기존 모델 mae_z가 달라지지 않는지 확인
    s0 = te0.groupby(["model_id", "fold"]).ae_z.mean().groupby("model_id").mean()
    s1 = te.groupby(["model_id", "fold"]).ae_z.mean().groupby("model_id").mean()
    log(f"  기존 모델 mae_z 최대 변화 {np.abs(s0 - s1.reindex(s0.index)).max():.2e}; "
        f"PP-Former {s1[OURS]:.4f}")

    season = te.groupby(["model_id", "fold"]).agg(mae_z=("ae_z", "mean"), mae=("ae", "mean")).reset_index()
    zs = season.pivot(index="model_id", columns="fold", values="mae_z")
    ms = season.pivot(index="model_id", columns="fold", values="mae")
    show = fm_ids + list(COMP)
    rows = []
    for m in show:
        r = dict(model_id=m, display=COMP.get(m, m), mae_z=zs.loc[m].mean(), mae=ms.loc[m].mean())
        for f in zs.columns:
            r[f"mae_z_{f}"] = zs.loc[m, f]
        for ref, tag in ((OURS, "ppformer"), (RIDGE, "ridge")):
            if m == ref:
                continue
            diff = zs.loc[m] - zs.loc[ref]
            t_, p_ = stats.ttest_1samp(diff, 0.0)
            r[f"d_{tag}"] = diff.mean(); r[f"p_{tag}"] = p_
            r[f"better_{tag}"] = f"{int((diff < 0).sum())}/{len(diff)}"
        rows.append(r)
    S = pd.DataFrame(rows).sort_values("mae_z")

    # 경보 지표 (선택) — model_compare.season_metrics 경로, 공통점 제한 동일
    try:
        import model_compare as MC
        keep = set(map(tuple, te[cell].drop_duplicates().itertuples(index=False)))
        a = allm[allm.model_id.isin(show)]
        mask = pd.MultiIndex.from_frame(a[cell]).isin(keep)
        d_c = a[(a.split != "test") | mask].copy(); d_c["seed"] = 0
        M = MC.season_metrics(d_c, ctx)
        A = M.groupby("model_id")[["rec_mfar", "auc_cell"]].mean()
        S = S.merge(A, left_on="model_id", right_index=True, how="left")
    except Exception as e:
        log(f"  경보 지표 생략: {type(e).__name__}: {e}")

    S.to_csv(RES / "fm_zeroshot_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    log(S.round(4).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "predict":
        predict(sys.argv[2])
    elif cmd == "check":
        check()
    elif cmd == "eval":
        evaluate()
