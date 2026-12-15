"""체크리스트 실험의 결과 예측 (2026-10-10, 실행 전 기록 — docs/plan_1010_superiority.md 7장) — 주관적 사전분포를 시즌별 승패·검정으로 전파하는 몬테카를로.

데이터가 아니라 '믿음'을 계산하는 것이다. 입력값(아래 PRIORS)의 근거는 답변에 적는다.
음수 = sMAE 감소(개선).
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261010)
N = 200_000
S = 4  # F2 F3 F4 F5
PP = np.array([0.4326, 0.3991, 0.5038, 0.8646])
RID = np.array([0.4154, 0.3311, 0.6711, 0.8403])
GAT = np.array([0.3863, 0.4073, 0.5938, 0.8655])
GAN = np.array([0.3915, 0.4132, 0.5155, 0.9020])

d_pp = np.zeros((N, S)); d_r = np.zeros((N, S)); d_g = np.zeros((N, S)); d_n = np.zeros((N, S))

# H1 데이터 동등화 — 기준선 재적합 효과(F2 크게 개선, F4·F5 악화)의 축소판. 기준선은 이미 재적합 상태라 변화 없음.
h1_mean = np.array([-0.035, -0.010, +0.010, +0.020])
d_pp += h1_mean + rng.normal(0, 0.03, (N, S))

# H2 후보 결합(중앙값 판) — 보정 시즌에서 선택과 동률, 테스트 진단상 선택 ≈ 중앙값 → 작은 이득
common = rng.normal(-0.005, 0.008, (N, 1))
d_pp += common + rng.normal(0, 0.006, (N, S))
# 공정성: 기준선도 같은 원리(상위 설정 평균) → GBM 소폭, Ridge 거의 0
d_g += rng.normal(-0.003, 0.006, (N, 1)); d_n += rng.normal(-0.002, 0.005, (N, 1))

# 2·3순위 설계: (단계 A 통과 확률, 통과 시 시즌 평균 테스트 효과, 효과 불확실성, 기준선이 같은 열을 받을 때 기준선 효과 비율)
DESIGNS = {
    "H3 계절 기억":   (0.30, -0.015, 0.015, 0.25),
    "H4 국면별 혼합": (0.25, -0.010, 0.012, 0.00),
    "H5 달력":        (0.25, -0.008, 0.010, 0.50),
    "H6 연령군 선행": (0.25, -0.008, 0.010, 0.50),
    "H7 절대습도":    (0.15, -0.005, 0.008, 0.50),
    "H8 공동 학습":   (0.25, -0.012, 0.015, 0.00),
    "H9 합성 사전학습": (0.15, -0.015, 0.020, 0.00),
}
n_pass = np.zeros(N)
for name, (p, m, s, share) in DESIGNS.items():
    ok = rng.random((N, 1)) < p
    n_pass += ok[:, 0]
    eff = rng.normal(m, s, (N, 1)) + rng.normal(0, s * 0.5, (N, S))   # 공통 + 시즌별
    d_pp += ok * eff
    if share > 0:
        be = ok * (share * eff + rng.normal(0, 0.003, (N, S)))
        d_r += be; d_g += be; d_n += be

# 같은 실패 지점을 겨냥하는 설계끼리 겹침 → 여러 개가 통과하면 합이 덜 커진다(포화)
over = np.clip(n_pass - 1, 0, None)[:, None]
d_pp = d_pp * (1.0 / (1.0 + 0.25 * over))

pp = PP + d_pp; r = RID + d_r; g = GAT + d_g; n = GAN + d_n
best3 = np.minimum(np.minimum(r, g), n)


def q(x):
    return np.percentile(x, [10, 50, 90]).round(3)


print("PP 4시즌 평균 sMAE 10/50/90%:", q(pp.mean(1)), " (지금 0.550)")
print("PP 개선폭 평균:", round(float((PP.mean() - pp.mean(1)).mean()), 4))
for nm, b in [("Ridge-AT", r), ("GBM-AT", g), ("GBM-anchored", n), ("셋 중 시즌별 최강", best3)]:
    gap = pp.mean(1) - b.mean(1)
    wins = (pp < b).sum(1)
    diff = pp - b
    t = diff.mean(1) / (diff.std(1, ddof=1) / 2)
    p = 2 * stats.t.sf(np.abs(t), 3)
    print(f"{nm:14s} 격차 50%={np.median(gap):+.3f}  승리 시즌 분포 " +
          " ".join(f"{k}:{(wins == k).mean():.2f}" for k in range(5)) +
          f"  P(p<.05 & 우위)={((p < .05) & (gap < 0)).mean():.3f}")
print("통과 설계 수 분포:", {k: round(float((n_pass == k).mean()), 3) for k in range(5)})
print("시즌별 1위가 될 확률(셋 모두 이김):", ((pp < best3).mean(0)).round(2))
