"""준합성 인과 실험 (리뷰 §2) — "MSE가 피크 과소예측의 원인인가"를 분리 검증한다.

원고의 기존 논증은 "여러 MSE 모델에서 과소예측이 관찰되었다"는 **관찰적 근거**뿐이었다.
이는 (i) MSE라는 목적함수의 성질, (ii) 우편향 분포, (iii) 피크 희소성,
(iv) 테스트 시즌의 기록적 피크(분포 이동) 를 구분하지 못한다.

여기서는 자료생성과정을 직접 통제해 네 요인을 분리한다.
데이터만 바꾸고 **모델·손실·학습 코드는 본 실험과 동일**하게 유지한다.

  S1_symmetric   대칭 진폭분포 + 대칭 잡음, 분포 이동 없음
                 → MSE 자체가 원인이라면 여기서도 음의 편향이 나와야 한다
  S2_skewed      우편향 진폭분포 (실제 ILI에 가까움), 분포 이동 없음
  S3_rare        피크 희소성 조작 (고ILI 비율 ↓)
  S4_shift       테스트 시즌 진폭을 학습 최대치의 m배로 (m=0.8/1.0/1.3/1.6)

각 조건에서 mse / proposed 두 손실을 같은 시드로 학습해 고구간 편향을 비교한다.
결론이 "MSE 고유의 성질"이 아니라 "분포 이동·희소성"에 달려 있다면,
논문의 주장은 그 수준으로 낮춰야 한다.
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from dl_baselines import DLinear
import losses as LOSSES
from train import RES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEEKS = 52
L, H = 16, 4


class Cfg:
    """losses.* 가 기대하는 최소 설정 객체."""
    amp_weight = 0.0; slope_weight = 0.10
    peak_area_weight = 2.0; overestimate_weight = 0.3
    delta_loss_weight = 0.0; pinball_q = 0.9; focal_gamma = 1.0


# ------------------------------------------------------------------ 생성기
def make_season(amp, rng, skew_noise, peak_w=5.0, base=2.0, noise=0.6):
    t = np.arange(WEEKS)
    c = 20 + rng.normal(0, 1.5)
    y = base + amp * np.exp(-0.5 * ((t - c) / peak_w) ** 2)
    if skew_noise:                      # 승법 로그정규 잡음 → 우편향·이분산
        y = y * rng.lognormal(0, noise * 0.25, WEEKS)
    else:                               # 가법 정규 잡음 → 대칭·등분산
        y = y + rng.normal(0, noise, WEEKS)
    return np.clip(y, 0, None)


def make_panel(n_train=6, skew_amp=True, skew_noise=True, rare=1.0,
               test_mult=1.0, seed=0):
    """학습 n_train 시즌 + val 1 + test 1. rare<1이면 피크 폭을 줄여 고ILI 주를 희소화."""
    rng = np.random.default_rng(seed)
    amps = []
    for _ in range(n_train + 1):
        if skew_amp:
            a = float(np.exp(rng.normal(np.log(20), 0.45)))      # 우편향 진폭
        else:
            a = float(rng.normal(20, 8))                          # 대칭 진폭
        amps.append(max(a, 3.0))
    tr_amps = amps[:n_train]
    te_amp = max(tr_amps) * test_mult
    seasons = [make_season(a, rng, skew_noise, peak_w=5.0 * rare) for a in amps]
    seasons.append(make_season(te_amp, rng, skew_noise, peak_w=5.0 * rare))
    y = np.concatenate(seasons)
    split = np.concatenate([np.full(WEEKS * n_train, 0),
                            np.full(WEEKS, 1), np.full(WEEKS, 2)])
    return y, split, dict(train_amps=tr_amps, test_amp=te_amp)


def featurize(y):
    """실험 본체와 같은 구조의 피처 (ili, delta, lags, 계절 위상)."""
    t = np.arange(len(y))
    lag = lambda k: np.concatenate([np.full(k, np.nan), y[:-k]])
    F = np.stack([y, y - lag(1), lag(1), lag(2), lag(3),
                  np.sin(2 * np.pi * (t % WEEKS) / WEEKS),
                  np.cos(2 * np.pi * (t % WEEKS) / WEEKS)], 1)
    return np.nan_to_num(F, nan=0.0)


def windows(F, y, split, which):
    o = [t for t in range(L - 1, len(y) - H) if (split[t + 1:t + 1 + H] == which).all()]
    if not o:
        return None
    X = np.stack([F[t - L + 1:t + 1] for t in o])
    Y = np.stack([y[t + 1:t + 1 + H] for t in o])
    return np.array(o), X, Y


# ------------------------------------------------------------------ 학습
def fit_predict(F, y, split, loss_name, seed, hi_thr, lo_thr, epochs=300, patience=30):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = (windows(F, y, split, k) for k in (0, 1, 2))
    if tr is None or va is None or te is None:
        return None
    # anchor(잔차) 예측 + 표준화 — 본 실험과 동일한 처리
    def prep(w):
        o, X, Y = w
        anc = X[:, -1, 0][:, None]
        return o, X, Y - anc, anc
    (otr, Xtr, Ytr, atr), (ova, Xva, Yva, ava), (ote, Xte, Yte, ate) = map(prep, (tr, va, te))
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-8
    ymu, ysd = Ytr.mean(), Ytr.std() + 1e-8
    T = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE)
    TY = lambda Y: torch.tensor((Y - ymu) / ysd, dtype=torch.float32, device=DEVICE)
    cfg = Cfg()
    fn = LOSSES.get(loss_name)
    model = DLinear(seq_len=L, pred_len=H, c_in=F.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, Yt = T(Xtr), TY(Ytr)
    # 구간 마스크는 **원단위 y 기준** (본 실험과 동일)
    Hi = torch.tensor(tr[2] >= hi_thr, device=DEVICE)
    Lo = torch.tensor(tr[2] < lo_thr, device=DEVICE)
    Xv, Yv = T(Xva), TY(Yva)
    best, bstate, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        loss = fn(model(Xt), Yt, cfg, Hi, Lo)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = float((model(Xv) - Yv).abs().mean())
        if v < best - 1e-5:
            best, bstate, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    if bstate: model.load_state_dict(bstate)
    model.eval()
    with torch.no_grad():
        p = model(T(Xte)).cpu().numpy() * ysd + ymu + ate
    return te[0], p, tr[2] + atr


def run_condition(name, seeds=(0, 1, 2, 3, 4), **kw):
    rows = []
    for sd in seeds:
        y, split, info = make_panel(seed=sd, **kw)
        F = featurize(y)
        ytr = y[split == 0]
        hi_thr, lo_thr = np.quantile(ytr, 0.85), np.quantile(ytr, 0.5)
        high_thr = np.quantile(ytr, 0.90)
        for ln in ("mse", "proposed"):
            r = fit_predict(F, y, split, ln, sd, hi_thr, lo_thr)
            if r is None: continue
            ote, p, _ = r
            for h in range(1, H + 1):
                tau = ote + h
                yt, yp = y[tau], p[:, h - 1]
                m = yt >= high_thr
                rows.append(dict(
                    condition=name, loss=ln, seed=sd, horizon=h,
                    high_bias=float(np.mean(yp[m] - yt[m])) if m.any() else np.nan,
                    high_bias_rel=float(np.mean((yp[m] - yt[m]) / yt[m])) if m.any() else np.nan,
                    mae=float(np.mean(np.abs(yp - yt))),
                    pie_signed=float((yp.max() - yt.max()) / yt.max()),
                    high_frac=float(m.mean()),
                    test_over_train=float(y[split == 2].max() / ytr.max()),
                    **{k: v for k, v in kw.items() if np.isscalar(v)}))
    return rows


CONDITIONS = [
    # 이름,               진폭 우편향, 잡음 우편향, 희소성, 테스트 진폭 배수
    ("S1_symmetric",      dict(skew_amp=False, skew_noise=False, rare=1.0, test_mult=1.0)),
    ("S2_skewed",         dict(skew_amp=True,  skew_noise=True,  rare=1.0, test_mult=1.0)),
    ("S3a_rare0.6",       dict(skew_amp=True,  skew_noise=True,  rare=0.6, test_mult=1.0)),
    ("S3b_rare0.3",       dict(skew_amp=True,  skew_noise=True,  rare=0.3, test_mult=1.0)),
    ("S4a_shift0.8",      dict(skew_amp=True,  skew_noise=True,  rare=1.0, test_mult=0.8)),
    ("S4b_shift1.3",      dict(skew_amp=True,  skew_noise=True,  rare=1.0, test_mult=1.3)),
    ("S4c_shift1.6",      dict(skew_amp=True,  skew_noise=True,  rare=1.0, test_mult=1.6)),
    ("S5_sym_shift1.6",   dict(skew_amp=False, skew_noise=False, rare=1.0, test_mult=1.6)),
]


def main(seeds=(0, 1, 2, 3, 4)):
    out, t0 = [], time.time()
    for name, kw in CONDITIONS:
        out += run_condition(name, seeds, **kw)
        print(f"  {name:18s} ({time.time()-t0:.0f}s)", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(RES / "synthetic_causal.csv", index=False)
    piv = d.pivot_table(index="condition", columns="loss",
                        values=["high_bias_rel", "mae", "pie_signed"], aggfunc="mean")
    pd.set_option("display.width", 200)
    print("\n=== 조건별 고ILI 상대편향 (음수 = 과소예측) ===")
    print(piv.round(4).to_string())
    print("\n해석 지침: S1(대칭·이동없음)에서도 mse의 편향이 크게 음수라면 'MSE 자체가 원인'을 지지한다.")
    print("            S1에서 0에 가깝고 S4c(기록적 피크)에서만 음수가 커지면 원인은 분포 이동이다.")
    return d


if __name__ == "__main__":
    main()
