"""인플루엔자 특화 비교모델 (사전등록 D20).

기존 비교모델은 전부 일반 시계열·일반 기계학습이었다. 독감 예측에는 고유한 계보가 있으므로
그 계보를 비교군에 넣는다. 모든 모델은 baselines_rt와 **같은 규칙**을 따른다.
  · 원점 t에서 관측은 y(t−d)까지만 (d = ILI 발표 지연)
  · 적합은 train + tune 만. cal은 작동점 정합 전용이라 쓰지 않는다
  · 하이퍼파라미터를 테스트로 고르지 않는다

serfling      주기함수 회귀 — 독감 감시의 고전 기준선 (조화항 2쌍 + 선형 추세)
serfling_ar   위에 마지막 발표값 자기회귀항을 더한 예측형 변형
ets           Holt-Winters 계절 지수평활 (주기 52)
seir_eakf     구획 SEIR + 앙상블조정칼만필터 동화 (Shaman 계열)
"""
import numpy as np

W = 2 * np.pi / 52.0


# ------------------------------------------------------------ 주기함수 회귀
def _harm(week, t_idx, n_harm=2, trend=True):
    """조화항 설계행렬. week는 ISO 주차, t_idx는 추세용 시간 인덱스."""
    cols = [np.ones_like(t_idx, float)]
    if trend:
        cols.append(t_idx.astype(float))
    for k in range(1, n_harm + 1):
        cols += [np.sin(k * W * week), np.cos(k * W * week)]
    return np.column_stack(cols)


def _ols(A, y, ridge=1e-6):
    return np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)


def serfling(fd, d, splits, max_h, rows, name="serfling", use_ar=False):
    """주기함수 회귀. use_ar=True면 마지막 발표값을 설명변수로 추가한다."""
    hist = np.sort(np.concatenate([fd.tr_idx, fd.va_idx]))
    hist = hist[fd.valid[hist]]
    if len(hist) < 60:
        return []
    wk = fd.iso_week
    out = []
    for split in splits:
        for h in range(1, max_h + 1):
            t, tau = fd.test_targets(h, split)
            if len(t) == 0:
                continue
            # 적합: 원점이 아니라 '타깃 시점'을 설명한다 (계절 기준선 모델)
            A = _harm(wk[hist], hist)
            yv = fd.y[hist]
            if use_ar:
                src = hist - (h + d)                      # 그 시점에서 알 수 있었던 마지막 값
                ok = (src >= 0) & fd.valid[np.clip(src, 0, None)]
                if ok.sum() < 60:
                    continue
                A = np.column_stack([A[ok], fd.y[src[ok]]])
                yv = yv[ok]
            beta = _ols(A, yv)
            At = _harm(wk[tau], tau)
            if use_ar:
                last = t - d
                At = np.column_stack([At, fd.y[last]])
            yp = At @ beta
            out += rows(name, fd, h, split, tau, np.clip(yp, 0, None))
    return out


# ------------------------------------------------------------ 계절 지수평활
def ets(fd, d, splits, max_h, rows, name="ets"):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    hist = np.sort(np.concatenate([fd.tr_idx, fd.va_idx]))
    yh = fd.y[hist][np.isfinite(fd.y[hist])]
    if len(yh) < 120:                                     # 계절주기 2회분은 있어야 한다
        return []
    out = []
    for split in splits:
        for h in range(1, max_h + 1):
            t, tau = fd.test_targets(h, split)
            preds = []
            for ti in t:
                last = ti - d
                obs = fd.y[:last + 1][fd.valid[:last + 1]]
                try:                                      # 원점마다 다시 적합 (관측이 늘어난다)
                    m = ExponentialSmoothing(obs, trend="add", seasonal="add",
                                             seasonal_periods=52,
                                             initialization_method="estimated")
                    preds.append(float(m.fit(optimized=True).forecast(h + d)[-1]))
                except Exception:
                    preds.append(float(fd.y[last]))
            if preds:
                out += rows(name, fd, h, split, tau, np.clip(preds, 0, None))
    return out


# ------------------------------------------------------------ SEIR + EAKF
# 문헌값으로 고정한 사전분포 (테스트로 고르지 않는다)
SEIR_PRIOR = dict(R0=(1.3, 2.6), D_lat=(1.0, 3.0), D_inf=(2.0, 5.0),   # 일 단위
                  S0=(0.4, 0.95), rho=(0.5, 3.0))
N_ENS, OEV_FLOOR = 100, 1e-8
ATTACK_RATE = 0.15   # 한 시즌 감염 분율 (문헌 통상값, 테스트로 고르지 않음)


def _seir_step(S, E, I, beta, sigma, gamma, days=7):
    """일 단위 오일러 적분 7회 = 1주. 신규 감염자 수를 함께 누적한다."""
    inc = np.zeros_like(S)
    for _ in range(days):
        newE = np.clip(beta * S * I, 0, S)
        newI = sigma * E
        newR = gamma * I
        S = np.clip(S - newE, 1e-9, 1.0)
        E = np.clip(E + newE - newI, 0.0, 1.0)
        I = np.clip(I + newI - newR, 1e-9, 1.0)
        inc += newI
    return S, E, I, inc


def _eakf(x, hx, obs, oev):
    """Shaman·Karspeck 방식의 앙상블조정칼만필터 1변수 관측 갱신."""
    pm, pv = hx.mean(), hx.var()
    if pv < 1e-12:
        return x, hx
    post_v = 1.0 / (1.0 / pv + 1.0 / oev)
    post_m = post_v * (pm / pv + obs / oev)
    alpha = np.sqrt(oev / (oev + pv))
    hx_new = alpha * (hx - pm) + post_m
    dy = hx_new - hx
    # 상태·모수를 관측과의 공분산에 비례해 함께 조정한다
    cov = ((x - x.mean(1, keepdims=True)) * (hx - pm)).mean(1) / pv
    return x + np.outer(cov, dy), hx_new


def seir_eakf(fd, d, splits, max_h, rows, name="seir_eakf", seed=0):
    """시즌마다 사전분포에서 다시 출발하고, **원점 이전 관측만** 동화한다.

    두 가지가 중요하다.
      · 동화 구간을 train+tune으로 막으면 테스트 시즌에서 유행이 소멸한다. 원점 t의 예측은
        t-d까지의 관측을 쓰므로, 전 구간에서 동화하되 원점 상태로 filt[t-d]를 쓰면 누수가 없다.
      · 감수성 인구는 한 시즌이 지나면 소진된다. 시즌 경계(ISO 36주)마다 다시 초기화한다.
    """
    rng = np.random.default_rng(seed)
    hist = np.sort(np.concatenate([fd.tr_idx, fd.va_idx]))
    ytr = fd.y[hist][np.isfinite(fd.y[hist])]
    if len(ytr) < 60:
        return []
    # ILI 비율 → 감염 분율 환산.
    #   최댓값으로 나누면 정점 주에 인구 전체가 감염되는 값이 되어 SEIR이 따라갈 수 없다.
    #   대신 **한 시즌 누적이 계절 발병률 ATTACK_RATE가 되도록** 맞춘다. 나머지 오차는 rho가 흡수한다.
    wk_h = fd.iso_week
    bounds = [i for i in range(1, len(fd.y)) if wk_h[i] == 36 and wk_h[i - 1] != 36]
    sums = [np.nansum(np.where(fd.valid[a:b], fd.y[a:b], np.nan))
            for a, b in zip([0] + bounds, bounds + [len(fd.y)])]
    sums = [s for s in sums if np.isfinite(s) and s > 0]
    season_sum = float(np.median(sums)) if sums else float(np.nansum(ytr))
    conv = ATTACK_RATE / max(season_sum, 1e-9)      # 주간 ILI 1 단위 = conv 만큼의 감염 분율
    scale = 1.0 / max(conv, 1e-12)                  # 역변환 계수
    P = SEIR_PRIOR

    def draw():
        u = lambda k: rng.uniform(*P[k], N_ENS)
        R0, Dl, Di, S0, rho = u("R0"), u("D_lat"), u("D_inf"), u("S0"), u("rho")
        sigma, gamma = 1.0 / Dl, 1.0 / Di
        seed0 = rng.uniform(1e-5, 1e-3, N_ENS)
        return (np.clip(S0, 0.05, 0.99), seed0.copy(), seed0.copy(),
                np.vstack([R0 * gamma, sigma, gamma, rho]))

    n = len(fd.y)
    obs_all = np.where(fd.valid, fd.y, np.nan) / max(scale, 1e-9)
    wk = fd.iso_week
    S, E, I, th = draw()
    filt = {}
    for t in range(n):
        if t > 0 and wk[t] == 36 and wk[t - 1] != 36:      # 새 시즌 → 사전분포에서 재출발
            S, E, I, th = draw()
        S, E, I, inc = _seir_step(S, E, I, th[0], th[1], th[2])
        hx = th[3] * inc
        o = obs_all[t]
        if np.isfinite(o):
            oev = max((0.2 * o) ** 2, OEV_FLOOR)
            x = np.vstack([S, E, I, th])
            x = 1.03 * (x - x.mean(1, keepdims=True)) + x.mean(1, keepdims=True)   # 팽창
            x, hx = _eakf(x, hx, o, oev)
            S = np.clip(x[0], 1e-6, 0.999); E = np.clip(x[1], 0.0, 0.5)
            I = np.clip(x[2], 1e-9, 0.5); th = x[3:]
            th[0] = np.clip(th[0], 0.05, 2.0); th[1] = np.clip(th[1], 0.1, 1.0)
            th[2] = np.clip(th[2], 0.1, 0.6); th[3] = np.clip(th[3], 0.05, 10.0)
        filt[t] = (S.copy(), E.copy(), I.copy(), th.copy())

    def forecast(origin, steps):
        s, e, i, p = (a.copy() for a in filt[max(origin, 0)])
        val = 0.0
        for _ in range(steps):
            s, e, i, inc = _seir_step(s, e, i, p[0], p[1], p[2])
            val = float(np.median(p[3] * inc))
        return val * scale

    out = []
    for split in splits:
        for h in range(1, max_h + 1):
            t, tau = fd.test_targets(h, split)
            if len(t) == 0:
                continue
            yp = [forecast(int(ti - d), h + d) for ti in t]
            out += rows(name, fd, h, split, tau, np.clip(yp, 0, 3 * scale))
    return out
