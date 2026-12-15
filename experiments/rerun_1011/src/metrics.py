"""평가 지표 (설계서 §4). 모든 지표는 원단위(ILI per 1,000 외래환자)로 계산."""
import numpy as np
import pandas as pd

EPS = 1e-8


# ---------------------------------------------------------------- 일반 정확도
def mae(y, p):  return float(np.nanmean(np.abs(p - y)))
def rmse(y, p): return float(np.sqrt(np.nanmean((p - y) ** 2)))

def smape(y, p):
    d = (np.abs(y) + np.abs(p)) / 2.0
    return float(np.nanmean(np.abs(p - y) / np.maximum(d, EPS)) * 100)


def mape(y, p, floor=1.0):
    """MAPE(%). **반드시 원단위로 계산** — z-score 값은 0을 가로질러 분모가 발산한다.
    floor: 분모 하한 (ILI가 0에 가까운 비유행기에서 폭주 방지; 원단위 1.0/1,000)."""
    d = np.maximum(np.abs(y), floor)
    return float(np.nanmean(np.abs(p - y) / d) * 100)


def pcc(y, p):
    """Pearson 상관. 선형 변환에 불변이므로 z-score/원단위에서 값이 같다."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    if len(y) < 3 or y.std() < EPS or p.std() < EPS:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])

def mase(y, p, y_train, m: int = 52):
    """계절 naive(m주 전) 기준 MASE. 분모는 학습 구간에서 산출."""
    yt = np.asarray(y_train, float)
    yt = yt[~np.isnan(yt)]
    if len(yt) <= m:
        m = 1
    denom = np.mean(np.abs(yt[m:] - yt[:-m])) if len(yt) > m else np.nan
    if not np.isfinite(denom) or denom < EPS:
        return np.nan
    return float(np.nanmean(np.abs(p - y)) / denom)


# ------------------------------------------------------------- peak-aware 지표
def peak_intensity_error(y, p):
    """PIE = |max(p) - max(y)| / max(y)   (시즌 궤적 단위)"""
    ym, pm = np.nanmax(y), np.nanmax(p)
    return float(abs(pm - ym) / max(abs(ym), EPS))


def peak_intensity_signed(y, p):
    """부호 있는 상대 피크 오차. 음수 = 과소예측."""
    ym, pm = np.nanmax(y), np.nanmax(p)
    return float((pm - ym) / max(abs(ym), EPS))


def peak_timing_error(y, p, weeks=None):
    """PTE = |argmax(p) - argmax(y)| (주). signed도 함께 반환(양수=예측이 늦음)."""
    iy, ip = int(np.nanargmax(y)), int(np.nanargmax(p))
    if weeks is not None:
        d = float(weeks[ip] - weeks[iy])
    else:
        d = float(ip - iy)
    return abs(d), d


def peak_window_mae(y, p, half_width: int = 3):
    """실제 피크 ±half_width 주 구간 MAE."""
    i = int(np.nanargmax(y))
    s, e = max(0, i - half_width), min(len(y), i + half_width + 1)
    return mae(y[s:e], p[s:e])


def high_ili_metrics(y, p, threshold):
    """학습셋 기준 고정 임계 이상 구간의 MAE와 부호오차(편향)."""
    m = y >= threshold
    if m.sum() == 0:
        return dict(high_mae=np.nan, high_bias=np.nan, high_n=0)
    return dict(
        high_mae=float(np.mean(np.abs(p[m] - y[m]))),
        high_bias=float(np.mean(p[m] - y[m])),   # 음수 = 과소예측
        high_n=int(m.sum()),
    )


def alarm_metrics(y, p, threshold):
    """유행 임계 초과 탐지: precision/recall/F1/FAR + 최초 초과 선행시간."""
    ay, ap = y >= threshold, p >= threshold
    tp = int((ay & ap).sum()); fp = int((~ay & ap).sum()); fn = int((ay & ~ap).sum())
    tn = int((~ay & ~ap).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec  = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if np.isfinite(prec) and np.isfinite(rec) and prec + rec > 0 else np.nan
    far = fp / (fp + tn) if fp + tn else np.nan
    # 선행시간: 실제 최초 초과 주 - 예측 최초 초과 주 (양수 = 예측이 먼저 경보)
    onset_y = int(np.argmax(ay)) if ay.any() else None
    onset_p = int(np.argmax(ap)) if ap.any() else None
    lead = float(onset_y - onset_p) if (onset_y is not None and onset_p is not None) else np.nan
    return dict(alarm_prec=prec, alarm_rec=rec, alarm_f1=f1, alarm_far=far, lead_time=lead)


# ------------------------------------------------------------------- 종합 평가
def evaluate_trajectory(y, p, weeks, y_train, high_threshold, alarm_threshold):
    """단일 (시즌 × 연령군 × 호라이즌) 궤적에 대한 전체 지표."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    w = np.asarray(weeks)[ok] if weeks is not None else None
    if len(y) < 5:
        return None
    pte_abs, pte_signed = peak_timing_error(y, p, None)
    out = dict(
        n=len(y),
        mae=mae(y, p), rmse=rmse(y, p), smape=smape(y, p),
        mape=mape(y, p), pcc=pcc(y, p),
        mase=mase(y, p, y_train),
        pie=peak_intensity_error(y, p),
        pie_signed=peak_intensity_signed(y, p),
        pte=pte_abs, pte_signed=pte_signed,
        peak_win_mae=peak_window_mae(y, p),
    )
    out.update(high_ili_metrics(y, p, high_threshold))
    out.update(alarm_metrics(y, p, alarm_threshold))
    return out


# ---------------------------------------------------------- 확률예측 지표
# FluSight / Bracher et al. (2021) 표준 분위수 집합
FLUSIGHT_Q = np.array([0.010, 0.025, 0.050, 0.100, 0.150, 0.200, 0.250, 0.300,
                       0.350, 0.400, 0.450, 0.500, 0.550, 0.600, 0.650, 0.700,
                       0.750, 0.800, 0.850, 0.900, 0.950, 0.975, 0.990])


def interval_score(y, lo, hi, alpha):
    """구간 점수 IS_α = (u-l) + (2/α)(l-y)·1{y<l} + (2/α)(y-u)·1{y>u}"""
    return ((hi - lo)
            + (2.0 / alpha) * (lo - y) * (y < lo)
            + (2.0 / alpha) * (y - hi) * (y > hi))


def wis(y, q_pred, q_levels=FLUSIGHT_Q):
    """Weighted Interval Score (Bracher et al. 2021).

    y: (N,) 관측치 / q_pred: (N, Q) 분위수 예측 / q_levels: (Q,) 분위수 수준
    표준 가중: w_0 = 1/2 (중앙값), w_k = α_k/2 (구간). 낮을수록 우수.
    """
    y = np.asarray(y, float)
    q_pred = np.asarray(q_pred, float)
    ql = np.asarray(q_levels, float)
    med_i = int(np.argmin(np.abs(ql - 0.5)))
    med = q_pred[:, med_i]
    # 대칭 구간 쌍 (α_k = 2·하위분위수)
    lows = [i for i, v in enumerate(ql) if v < 0.5]
    total = 0.5 * np.abs(y - med)
    K = 0
    for i in lows:
        a = 2.0 * ql[i]
        j = int(np.argmin(np.abs(ql - (1.0 - ql[i]))))
        total = total + (a / 2.0) * interval_score(y, q_pred[:, i], q_pred[:, j], a)
        K += 1
    return float(np.mean(total / (K + 0.5)))


def pic(y, lo, hi):
    """Prediction Interval Coverage — 관측치가 구간에 들어간 비율."""
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo, float)) & (y <= np.asarray(hi, float))))


def sharpness(lo, hi):
    """구간 폭 평균 (좁을수록 sharp — coverage와 함께 봐야 의미가 있다)."""
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


# ------------------------------------------------------------------ 통계 검정
def diebold_mariano(e1, e2, h=1, power=2):
    """DM 검정 (HLN 소표본 보정). e1, e2 = 각 모델의 오차 시퀀스.
    반환 (DM 통계량, p-value). 음수 = 모델1이 우수."""
    from scipy import stats
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    ok = ~np.isnan(e1) & ~np.isnan(e2)
    e1, e2 = e1[ok], e2[ok]
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = len(d)
    if T < 8:
        return np.nan, np.nan
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:T - k] - dbar)) / T for k in range(h)]
    V = (gamma[0] + 2 * sum(gamma[1:])) / T
    if V <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(V)
    k = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)   # HLN 보정
    dm *= k
    p = 2 * (1 - stats.t.cdf(abs(dm), df=T - 1))
    return float(dm), float(p)


def holm_bonferroni(pvals):
    """Holm-Bonferroni 보정 p-value."""
    p = np.asarray(pvals, float)
    n = len(p); order = np.argsort(p); adj = np.empty(n)
    prev = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (n - rank) * p[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj
