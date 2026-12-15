"""H4 재설계 (리뷰 §7) — "|bias|≈16 이상에서 효과가 있다"는 **사후 도출 임계를 폐기**하고,
기저 편향과 개선폭의 **연속 관계**를 추정한다.

기존 문제
  임계값 16을 같은 데이터에서 눈으로 골라, 같은 데이터에서 "적용 기준"이라고 제시했다.
  독립 검증도 신뢰구간도 없었다.

수정 설계
  단위별로 (기저 MSE 모델의 피크 편향 b₀, 제안 손실 적용 시 편향 개선폭 Δ)를 짝지어
     Δ = α + β·b₀ + ε
  를 적합하고, **군집 부트스트랩**(계열/국가/조건 단위 복원추출)으로 β의 신뢰구간을 낸다.
  임계값은 보고하지 않는다. 필요하면 "Δ>0가 되는 b₀" 를 회귀선에서 유도해 CI와 함께 제시한다.

세 자료원에서 같은 분석을 반복한다 (일반화 근거).
  KR    한국 본실험 (계열×시드×시즌×연령×호라이즌)
  EXT   26개국 외부 복제 (국가×호라이즌)     ← 독립 표본에서의 확인
  SYN   준합성 실험 (조건×시드×호라이즌)     ← 원인 통제 하의 확인
그리고 **KR에서 적합한 회귀선으로 EXT의 개선폭을 예측**해 외부 타당도를 수치로 본다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import RES

RNG = np.random.default_rng(7)
N_BOOT = 5000


def _pairs(df, keys, cond_col, ref, alt, val="high_bias"):
    a = df[df[cond_col] == ref].set_index(keys)[val]
    b = df[df[cond_col] == alt].set_index(keys)[val]
    i = a.index.intersection(b.index)
    out = pd.DataFrame({"b0": a.loc[i], "b1": b.loc[i]}).reset_index()
    out["delta"] = out.b1 - out.b0                 # 양수 = 과소예측 완화(편향이 위로 이동)
    out["abs_gain"] = out.b0.abs() - out.b1.abs()  # 양수 = |편향| 감소
    return out.dropna()


def cluster_boot(d, cluster, n_boot=N_BOOT):
    """군집(계열/국가/조건) 복원추출로 회귀계수 CI. 단위 간 상관을 군집이 흡수한다."""
    gs = {k: g for k, g in d.groupby(cluster)}
    keys = list(gs)
    est = []
    for _ in range(n_boot):
        pick = RNG.choice(keys, size=len(keys), replace=True)
        s = pd.concat([gs[k] for k in pick], ignore_index=True)
        if s.b0.std() < 1e-9:
            continue
        est.append(np.polyfit(s.b0, s.abs_gain, 1))
    e = np.array(est)
    return dict(beta_lo=float(np.percentile(e[:, 0], 2.5)),
                beta_hi=float(np.percentile(e[:, 0], 97.5)),
                alpha_lo=float(np.percentile(e[:, 1], 2.5)),
                alpha_hi=float(np.percentile(e[:, 1], 97.5)),
                n_boot=len(e))


def fit_report(d, name, cluster):
    b, a = np.polyfit(d.b0, d.abs_gain, 1)
    r = np.corrcoef(d.b0, d.abs_gain)[0, 1]
    ci = cluster_boot(d, cluster)
    # 회귀선이 0을 넘는 지점 (있다면) — '임계'가 아니라 추정치+CI로 제시
    cross = -a / b if abs(b) > 1e-9 else np.nan
    out = dict(source=name, n=len(d), n_cluster=d[cluster].nunique(),
               beta=float(b), alpha=float(a), r=float(r), r2=float(r ** 2),
               zero_cross_b0=float(cross), **ci)
    return out


def kr(proto="P1_realtime", alt="proposed_L2"):
    c = pd.read_csv(RES / f"ext_cells_{proto}.csv")
    d = _pairs(c, ["family", "seed", "fold", "age_group", "horizon"], "condition", "A_mse", alt)
    return d, "family"


def ext(alt="proposed_L2"):
    e = pd.read_csv(RES / "external_val.csv")
    d = _pairs(e, ["country", "seed", "horizon"], "condition", "A_mse", alt)
    return d, "country"


def syn():
    s = pd.read_csv(RES / "synthetic_causal.csv")
    d = _pairs(s, ["condition", "seed", "horizon"], "loss", "mse", "proposed")
    return d, "condition"


def main(proto="P1_realtime"):
    rows, frames = [], {}
    for name, fn in [("KR", lambda: kr(proto)), ("EXT", ext), ("SYN", syn)]:
        try:
            d, cl = fn()
        except FileNotFoundError as e:
            print(f"  (건너뜀) {name}: {e}"); continue
        if len(d) < 10:
            print(f"  (건너뜀) {name}: n={len(d)}"); continue
        frames[name] = (d, cl)
        rows.append(fit_report(d, name, cl))
    R = pd.DataFrame(rows)
    R.to_csv(RES / "dose_response.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("=== 기저 편향 b₀ → |편향| 개선폭 회귀 (군집 부트스트랩 95% CI) ===")
    print(R.round(4).to_string(index=False))

    # KR 적합선으로 EXT 예측 → 외부 타당도
    if "KR" in frames and "EXT" in frames:
        dk, _ = frames["KR"]; de, _ = frames["EXT"]
        b, a = np.polyfit(dk.b0, dk.abs_gain, 1)
        pred = a + b * de.b0
        r = np.corrcoef(pred, de.abs_gain)[0, 1]
        mae = float(np.mean(np.abs(pred - de.abs_gain)))
        print(f"\nKR 적합선으로 EXT 예측: r={r:.3f}, MAE={mae:.3f} "
              f"(기울기 {b:.3f}, 절편 {a:.3f})")
        print("→ 이 값이 낮으면 '기저 편향이 크면 효과가 크다'는 규칙의 이식성이 약하다는 뜻.")
    return R


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1_realtime")
