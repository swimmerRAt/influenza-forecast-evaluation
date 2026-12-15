"""개정판 결과 보고서 생성 → docs/REVISED_RESULTS.md

리뷰 8개 지적에 대응하는 표를 한 문서로 모은다. 각 절은 지적 번호와 대응한다.
  §1 손실 대조 (사후보정·분위수회귀·가중·비대칭 포함)
  §2 MSE 인과성 (준합성 통제 실험)
  §3 실시간 프로토콜 (P1 주 결과 / P0 상한)
  §4 보정셋 분리 (conformal)
  §5 외부 검증 (18개국) + 층화 보고 (시즌·연령군·호라이즌·피크 규모)
  §6 통계 추론 4종
  §7 H4 연속 관계
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import RES, BASE
from eval_ext import _fold_ctx

DOC = BASE / "docs" / "REVISED_RESULTS.md"
PROTO = "P1_realtime"
REF = "A_mse"


def _md(df, floatfmt=4):
    return df.round(floatfmt).to_markdown()


def _exists(*names):
    return all((RES / n).exists() for n in names)


def sec_losszoo(proto=PROTO):
    f = RES / f"ext_summary_{proto}.csv"
    if not f.exists():
        return f"\n## §1 손실 대조 — (미생성: `ext_summary_{proto}.csv`)\n"
    t = pd.read_csv(f, index_col=0)
    cols = ["rec_mfar", "far_mfar", "rec_far15_oracle", "auc_cell", "auc", "prauc",
            "brier", "high_bias", "pte", "mae", "lead_op"]
    cols = [c for c in cols if c in t.columns]
    s = f"""
## §1 손실 대조 — "제안 손실은 단순 상향 이동 이상인가"

동일 백본(4계열) · 동일 분할 · 동일 시드에서 **목적함수만** 교체했다.
`rec_mfar`는 보정 시즌에서 오경보율을 0.15로 맞춘 작동점의 재현율(주 종점)이다.
고정 임계 재현율과 달리 **예측을 통째로 올려서는 개선되지 않는다.**

{_md(t[cols].sort_values('rec_mfar', ascending=False))}

- `A_mse`: 대조 기준 · `E1~E4`: 재학습 없는 사후 보정(가산·구간조건부 가산·선형·분위수사상)
- `C_pinball*`: 분위수 회귀 · `weight_hi`: 방향 무관 고ILI 가중 · `asym_*`: 구간 조건 없는 전역 비대칭

### 작동점이 완전히 맞지는 않는다 — 세 열을 같이 읽어야 한다

임계는 보정 시즌에서 FAR=0.15가 되도록 맞추지만, 보정→테스트 전이가 어긋나
**실제 테스트 FAR은 조건마다 0.09~0.18로 벌어진다.** 따라서 `rec_mfar`만 비교하면
판별력 차이와 보정 전이 품질 차이가 섞인다.

| 열 | 뜻 | 성격 |
|---|---|---|
| `rec_mfar` | 보정 시즌에서 맞춘 임계의 테스트 재현율 | **주 종점** (운영 달성 가능) |
| `far_mfar` | 그때 실제로 나온 테스트 FAR | 위 값을 읽는 데 **필수** |
| `rec_far15_oracle` | 테스트 ROC에서 FAR=0.15 지점의 재현율 | 진단용 **오라클** (운영 불가) |

오라클 열은 **보정→테스트 임계 전이 오차만** 제거한다. 순위 매김 능력만 남기는 것이 아니다 —
셀을 합쳐 계산하므로 셀 간 눈금맞춤 이득은 그대로 들어온다.
그 증거가 표의 `E4_qmap`이다: 셀 단위 분위수 사상일 뿐인데 오라클 재현율이 최상위권이다.

따라서 세 지표의 역할은 이렇게 갈린다.

| 지표 | 제거하는 것 | 남는 것 | 사후 보정으로 복제 가능? |
|---|---|---|---|
| `rec_mfar` | 없음 | 판별력 + 셀 눈금 + 임계 전이 | 가능 |
| `rec_far15_oracle` | 임계 전이 오차 | 판별력 + 셀 눈금 | **가능** (E4_qmap이 상위) |
| `auc_cell` | 임계 전이 + 셀 눈금 | **판별력만** | **불가능** |

**"사후 보정으로 복제 불가능한 개선"을 주장할 수 있는 지표는 여전히 `auc_cell` 하나뿐이다.**
오라클 열은 진단용이며, 테스트 자료로 임계를 정했으므로 이 값으로 성능을 주장하지 않는다.

### 두 개의 AUC를 구분해서 읽어야 한다

사후 보정 계수는 (계열·시드·시즌·연령·호라이즌) **셀 단위로** 적합된다.
따라서 E1~E4는 셀 *안에서만* 단조 변환이고, 셀을 합치면 단조가 아니다.

| 열 | 뜻 | 사후 보정으로 바꿀 수 있나 |
|---|---|---|
| `auc` | 셀을 모두 합쳐 계산 | **바꿀 수 있다** (셀 간 눈금맞춤 효과가 섞임) |
| `auc_cell` | 셀 내부 AUC의 평균 | **정의상 못 바꾼다** |

그러므로 "**사후 보정으로 복제 불가능한 개선**"을 주장할 수 있는 열은 `auc_cell` 하나뿐이다.
`auc` 에서의 개선은 손실 설계의 공로가 아니라 보정 계수 적합만으로도 얻어진다.
(검증: E1_shift의 `auc_cell`은 A_mse와 소수점 셋째 자리까지 같다. 남는 미세한 차이는
 예측을 0에서 자르는 clip이 만드는 동점 때문이다.)
"""
    return s


def sec_synth():
    f = RES / "synthetic_causal.csv"
    if not f.exists():
        return "\n## §2 MSE 인과성 — (미생성)\n"
    d = pd.read_csv(f)
    piv = d.pivot_table(index="condition", columns="loss",
                        values=["high_bias_rel", "mae"], aggfunc="mean")
    from scipy import stats
    rows = []
    for c, g in d.groupby("condition"):
        m = g[g.loss == "mse"].groupby(["seed", "horizon"]).high_bias_rel.mean()
        t, p = stats.ttest_1samp(m.dropna(), 0.0)
        rows.append(dict(condition=c, mse_bias_rel=float(m.mean()),
                         # 1e-4 미만은 반올림하면 "0"으로 찍혀 오해를 준다 → 문자열로 고정
                         p_vs0=(f"{p:.3g}" if p >= 1e-4 else "<1e-4"), n=len(m)))
    T = pd.DataFrame(rows).set_index("condition")
    return f"""
## §2 "MSE가 원인인가" — 자료생성과정을 통제한 준합성 실험

모델·손실·학습 코드를 고정하고 **데이터의 성질만** 바꾼다.
대칭 진폭·대칭 잡음·분포 이동 없음(S1)에서도 과소예측이 남는지가 핵심이다.

{_md(piv)}

MSE 조건의 고ILI 상대편향이 0과 다른지 (시드×호라이즌 단위):

{_md(T)}

**읽는 법**
- S1(대칭·이동 없음)에서도 음의 편향이 남으면 → 목적함수 자체의 기여가 존재한다.
- 그러나 희소성(S3)·기록적 피크(S4c)에서 편향이 몇 배로 커지면 →
  **주 원인은 MSE가 아니라 분포 이동과 피크 희소성**이다.
- 따라서 논문은 "MSE가 원인"이 아니라 "목적함수 불일치와 일관된 관찰"로 서술해야 한다.

**함께 보고해야 하는 상충** — 제안 손실은 모든 조건에서 편향을 0 근처로 되돌리지만
MAE는 1.5~1.6배 악화된다(위 표의 `('mae','mse')` vs `('mae','proposed')`).
편향 감소가 공짜가 아니라는 사실을 편향 표와 **같은 자리에** 적는다.
"""


def sec_protocol():
    a, b = RES / f"ext_summary_P1_realtime.csv", RES / "ext_summary_P0_hindcast.csv"
    if not a.exists():
        return "\n## §3 실시간 프로토콜 — (미생성)\n"
    A = pd.read_csv(a, index_col=0)
    s = "\n## §3 실시간 예측 프로토콜 — 주 결과는 P1, 기존 설정은 상한\n\n"
    if b.exists():
        B = pd.read_csv(b, index_col=0)
        cols = [c for c in ["rec_mfar", "auc", "mae", "high_bias"] if c in A.columns and c in B.columns]
        J = A[cols].join(B[cols], lsuffix="_P1", rsuffix="_P0")
        s += ("동일 조건에서 프로토콜만 바꾼 비교 (P0 = 동시점 검출률 사용, 기존 원고 설정):\n\n"
              + _md(J) + "\n\n")
        s += ("P0가 P1보다 좋다면 그 차이는 **운영에서는 쓸 수 없는 정보량**의 크기다.\n"
              "논문의 결론은 P1 열에 근거해야 하며, P0는 upper bound로만 제시한다.\n")
    else:
        s += "P0(사후적합) 재실행 결과 대기 중. 현재는 P1 결과만 확정.\n"
    f = RES / f"ext_lead_{PROTO}.csv"
    if f.exists():
        L = pd.read_csv(f).groupby("condition")[["lead_traj", "lead_op", "censored", "n_traj"]].mean()
        s += ("\n### 경보 선행시간 — 정의와 절단 명시\n\n"
              "`lead_op = (실제 개시주 − 예측 개시주) + h`. 개시는 **2주 연속 초과**로 정의하고,\n"
              "예측이 시즌 내에 끝내 교차하지 않은 궤적은 `censored`로 따로 센다(제외하지 않음).\n\n"
              + _md(L) + "\n")
    return s


def sec_external():
    f = RES / "external_val.csv"
    if not f.exists():
        return "\n## §5 외부 검증 — (미생성)\n"
    from scipy import stats
    d = pd.read_csv(f)
    u = d.groupby(["condition", "country"])[
        ["auc", "prauc", "rec_mfar", "far_mfar", "high_bias_rel", "mae", "pte"]].mean().reset_index()
    ref = u[u.condition == REF].set_index("country")
    rows = []
    for c in sorted(u.condition.unique()):
        if c == REF: continue
        cur = u[u.condition == c].set_index("country")
        i = ref.index.intersection(cur.index)
        for m in ["auc", "prauc", "rec_mfar", "high_bias_rel", "mae", "pte"]:
            dd = (cur.loc[i, m] - ref.loc[i, m]).dropna()
            if len(dd) < 3: continue
            t, p = stats.ttest_1samp(dd, 0.0)
            h = stats.sem(dd) * stats.t.ppf(0.975, len(dd) - 1)
            rows.append(dict(condition=c, metric=m, n_country=len(dd), delta=dd.mean(),
                             lo=dd.mean() - h, hi=dd.mean() + h, p=p))
    R = pd.DataFrame(rows)
    # 다중성 보정 (리뷰 §6) — 조건마다 6개 지표를 검정하므로 조건 내 Holm을 적용한다.
    # 보정 없이 30개 검정을 늘어놓고 "유의"를 고르면 바로 그 사후선택 비판을 다시 받는다.
    from stats_infer import holm
    R["p_holm"] = np.nan
    for c, g in R.groupby("condition"):
        R.loc[g.index, "p_holm"] = holm(g["p"].fillna(1.0).values)
    R.to_csv(RES / "external_paired.csv", index=False)
    ncty = int(u.groupby("country").size().shape[0])
    piv = u.groupby("condition")[["auc", "rec_mfar", "far_mfar", "high_bias_rel", "mae", "pte"]].mean()
    return f"""
## §5 외부 검증 — {ncty}개 독립 감시체계에서의 복제

`data/panel/pretrain_multi.csv`(유럽 ECDC·미국 ILINet·홍콩·일본)를 사전학습 코퍼스가 아니라
**독립 복제 표본**으로 사용했다. 국가마다 같은 프로토콜·같은 백본(DLinear)·같은 손실을 적용한다.
여기서는 **국가가 독립 단위**이므로, 계열×시드를 표본으로 쓰던 기존 검정보다 추론이 훨씬 견고하다.

국가 평균:

{_md(piv)}

기준(MSE) 대비 국가 단위 대응검정 (n = 국가 수, `p_holm` = 조건 내 Holm 보정):

{_md(R.set_index(['condition', 'metric']))}

`E1_shift`·`E2_shift_hi`·`E3_linear`는 **재학습 없이** MSE 예측만 변환한 대조군이다.
손실을 새로 설계한 조건이 이들을 넘지 못한다면, 그 이득은 손실 설계가 아니라
**사후 보정으로 얻을 수 있는 것**이다.

**이 표가 논문의 일반화 주장을 결정한다.** 여기서 제안 손실만의 우위가 없다면,
"아키텍처·데이터와 무관하게 작동한다"는 서술은 쓸 수 없다.
"""


def sec_strata(proto=PROTO):
    f = RES / f"ext_cells_{proto}.csv"
    if not f.exists():
        return "\n## §5b 층화 보고 — (미생성)\n"
    c = pd.read_csv(f)
    ctx = _fold_ctx()
    # 피크 규모 구간: 테스트 시즌 최대 / 학습 최대
    ratio = {}
    for (fold, age), v in ctx.items():
        pass
    import dataset as DS
    from splits import make_folds
    for fo in make_folds(nested=True):
        for a in DS.AGE_GROUPS:
            fd = DS.FoldData(fo, a, seq_len=16)
            if len(fd.te_idx) == 0: continue
            ratio[(fo.fold_id, a)] = float(np.nanmax(fd.y[fd.te_idx]) / np.nanmax(fd.y_train))
    c["peak_ratio"] = [ratio.get((f_, a), np.nan) for f_, a in zip(c.fold, c.age_group)]
    c["peak_bin"] = pd.cut(c.peak_ratio, [0, 0.9, 1.1, 99],
                           labels=["작은 피크(<0.9)", "비슷(0.9–1.1)", "기록적(>1.1)"])
    val = "high_bias_z" if "high_bias_z" in c.columns else "high_bias"
    out = []
    for key, label in [("fold", "시즌"), ("age_group", "연령군"),
                       ("horizon", "호라이즌"), ("peak_bin", "피크 규모")]:
        p = c.pivot_table(index=key, columns="condition", values=val, aggfunc="mean",
                          observed=False)
        keep = [x for x in [REF, "weight_hi_L2", "asym_mse_L2", "proposed_L2", "E2_shift_hi"]
                if x in p.columns]
        out.append(f"\n**{label}별 고ILI 편향 (학습 SD 단위, 음수=과소예측)**\n\n"
                   + _md(p[keep]) + "\n")
    return ("\n## §5b 층화 보고 — 평균 뒤에 숨은 이질성\n\n"
            "전체 평균만 제시하지 않는다. 제안 손실이 특정 시즌·연령군에서만 작동하는지 확인한다.\n\n"
            "편향은 **해당 폴드 학습 구간의 표준편차로 나눈 값**이다. 연령군 간 ILI 진폭이\n"
            "5배 넘게 차이 나므로, 원단위로 평균내면 진폭이 큰 군(7-12·13-18)이 표 전체를 지배한다.\n"
            + "".join(out)
            + """
**읽어야 할 두 가지**

1. 제안 손실의 편향 감소는 **모든 층에서 같은 방향**이다 — 특정 시즌·연령군에만 듣는 효과가 아니다.
   즉 편향 감소 자체는 견고하다. 운영 종점(작동점 재현율)에서 이득이 남지 않는 것과 구분해야 한다.
2. **연령군 제외(leave-one-age-group-out)는 수행하지 않았다.** 위 표는 연령군별 *층화 보고*이지
   미관측 연령군으로의 일반화 시험이 아니다. pooled 모델이 연령 임베딩을 쓰므로 학습에서
   빠진 연령군은 설계상 입력이 정의되지 않고, 리뷰가 이 항목을 요구한 맥락("외부 데이터가
   당장 어렵다면 최소한")은 18개 독립 감시체계 복제로 대체됐다. 이 판단을 한계에 명시한다.
3. `E2_shift_hi`는 편향을 거의 못 줄인다. **예측이 이미 고ILI 구간일 때만** 보정하는 규칙이라,
   모델이 애초에 낮게 예측해 고구간에 들어오지 못한 경우를 손댈 수 없기 때문이다.
   사후 보정이 학습 시점 개입을 온전히 대체하지 못하는 지점이며, 이것은 **제안 손실 쪽에 유리한** 증거다.
   그럼에도 주 종점에서 이득이 유의하지 않다는 사실은 따로 성립한다.
""")


def sec_stats(proto=PROTO):
    f = RES / f"stats_{proto}.csv"
    if not f.exists():
        return "\n## §6 통계 추론 — (미생성)\n"
    R = pd.read_csv(f)
    p = R[R.metric == "rec_mfar"][["condition", "delta", "lo", "hi", "p", "n_season",
                                   "boot_lo", "boot_hi", "boot_p", "me_p", "cr_p",
                                   "p_tost", "tost_equiv"]]
    q = R[R.metric != "rec_mfar"][["condition", "metric", "delta", "p", "p_holm", "boot_p", "me_p"]]
    return f"""
## §6 통계 추론 재설계 — 시드는 표본이 아니다

주 종점 `rec_mfar` (기준 {REF}) — 네 가지 추론을 **모두** 보고한다.

{_md(p.set_index('condition'))}

보조 종점 (Holm 보정):

{_md(q.set_index(['condition', 'metric']))}

### "차이 없음"과 "판단 불가"를 구분한다

시즌 단위 n=4는 검정력이 낮다. 차이검정이 기각에 실패했다는 것만으로는
**차이가 없다는 뜻이 아니다.** 그래서 여백 ±0.05의 등가성 검정(TOST)을 함께 싣는다.

| `p` (차이) | `p_tost` (등가) | 읽는 법 |
|---|---|---|
| 기각 | — | 차이 있음 |
| 기각 실패 | **기각** | 여백 안에서 **실질적으로 동등** |
| 기각 실패 | 기각 실패 | **결론 불가 — 검정력 부족** |

제안 손실(`proposed_L2`)은 셋째 칸에 해당한다: 차이도 등가도 말할 수 없다.
이 사실을 본문에 그대로 쓴다. 등가성이 성립한 조건들과 **섞어서 방어하지 않는다.**
"""


def sec_dose():
    f = RES / "dose_response.csv"
    if not f.exists():
        return "\n## §7 H4 연속 관계 — (미생성)\n"
    R = pd.read_csv(f)
    return f"""
## §7 H4 — "임계값"을 폐기하고 연속 관계로

기저 편향 b₀ (MSE 모델) → |편향| 개선폭 Δ 의 회귀. 군집 부트스트랩 95% CI.

{_md(R.set_index('source'))}

`zero_cross_b0`는 회귀선이 0을 지나는 지점이지만 **임계값이 아니다** — CI를 반드시 함께 읽는다.
서술은 다음 수준까지만 허용된다:
> "본 자료에서 기저 피크 편향이 큰 모델일수록 제안 손실의 개선폭이 큰 경향이 관찰되었다."
"""


def _prob_file():
    """개정판 확률예측 출력 찾기 — `cal_source` 열이 있는 것만 nested 재실행분이다."""
    import glob
    cands = sorted(glob.glob(str(RES / "preds_prob_*.csv")),
                   key=lambda f: Path(f).stat().st_mtime, reverse=True)
    for f in cands:
        head = pd.read_csv(f, nrows=3)
        if "cal_source" in head.columns and any(c.startswith("c0.") for c in head.columns):
            return Path(f)
    return None


def sec_conformal():
    """§4 — 보정셋을 분리했을 때와 검증셋을 재사용했을 때의 **경험적** 커버리지 비교."""
    import metrics as M
    f = _prob_file()
    if f is None:
        return ("\n## §4 conformal 보정셋 분리 — 코드 반영 완료, 재실행 대기\n\n"
                "`src/probabilistic.py`가 nested 4분할에서 **보정 전용 시즌(cal)** 으로 CQR을 수행하도록 수정되었다.\n"
                "출력에 `c*`(분리 보정)·`v*`(기존 검증셋 재사용)·`q*`(무보정) 세 벌을 모두 저장하므로,\n"
                "재실행 후 두 방식의 경험적 커버리지를 나란히 비교할 수 있다.\n"
                "어느 쪽이든 **formal coverage guarantee는 주장하지 않는다**(시계열 교환가능성 위반).\n")
    d = pd.read_csv(f)
    ctx = _fold_ctx()
    d["high"] = [ctx[(fo, a)]["high"] for fo, a in zip(d.fold, d.age_group)]
    d["is_high"] = d.y_true >= d.high
    ql = M.FLUSIGHT_Q
    schemes = {"c": "보정 전용 시즌 (분리 — 주 결과)",
               "v": "검증셋 재사용 (기존 방식)",
               "q": "무보정 (순수 MC Dropout)"}
    rows = []
    for name, g in d.groupby("model"):
        for pre, label in schemes.items():
            cols = [f"{pre}{q:.3f}" for q in ql]
            if not all(c in g.columns for c in cols):
                continue
            Qp = g[cols].to_numpy(float)
            y = g.y_true.to_numpy(float)
            lo95, hi95 = Qp[:, 1], Qp[:, -2]        # 0.025 / 0.975
            lo50, hi50 = Qp[:, 6], Qp[:, -7]        # 0.250 / 0.750
            m = g.is_high.to_numpy(bool)
            rows.append(dict(
                model=name, 보정=label,
                cov95=float(((y >= lo95) & (y <= hi95)).mean()),
                cov50=float(((y >= lo50) & (y <= hi50)).mean()),
                cov95_peak=float(((y >= lo95) & (y <= hi95))[m].mean()) if m.any() else np.nan,
                width95=float(np.mean(hi95 - lo95)),
                wis=M.wis(y, Qp, ql),
                wis_peak=M.wis(y[m], Qp[m], ql) if m.any() else np.nan, n=len(g)))
    T = pd.DataFrame(rows).set_index(["model", "보정"]).sort_index()
    return f"""
## §4 conformal 보정셋 분리 — 경험적 커버리지

리뷰 지적: 같은 검증 시즌을 (a) 조기종료·모델선택 (b) conformal 보정에 **동시에** 쓰면
CQR의 유한표본 커버리지 보장 전제(보정셋이 모델 적합과 독립)가 깨진다.

nested 4분할에서 **보정 전용 시즌(cal)** 으로 보정한 결과와, 기존처럼 검증셋을 재사용한
결과, 보정하지 않은 결과를 나란히 놓는다. 명목 수준은 95% / 50%다.

{_md(T)}

**이 표에서 실제로 보이는 것**

1. **보정셋 분리는 커버리지를 거의 바꾸지 않았다.** 검증셋 재사용 0.865~0.903 vs
   분리 0.868~0.909. 리뷰 §4의 우려(이중 사용이 낙관 편향을 만든다)는 **이 자료에서는
   크게 나타나지 않았다.** 그렇다고 기존 방식이 정당해지는 것은 아니다 —
   유한표본 보장의 전제가 깨진다는 사실은 결과와 무관하게 성립하므로, 분리한 쪽을 주 결과로 둔다.

2. **어느 방식도 명목 95%에 못 미친다** (0.87~0.91). 그러므로 본문 표현은
   "경험적 커버리지"여야 하고, 커버리지 보장을 주장해서는 안 된다.

3. **진짜 실패는 피크 구간이다.** `cov95_peak`이 0.52~0.66으로 전체(0.87~0.91)보다
   크게 낮다. 구간이 **정확히 필요한 곳에서** 좁다.
   Yoon et al.(2026)이 보고한 과소 커버와 같은 방향이며, 본 연구에서도 재현된다.

4. **보정 없는 MC Dropout은 쓸 수 없다** (95% 구간의 실제 커버리지 0.28~0.38).
   인식적 불확실성만 잡기 때문이다. 이 열은 CQR이 선택이 아니라 필수임을 보이는 대조군이다.

5. λ>0에서 피크 커버리지가 올라간다(0.517 → 0.590 → 0.664). 구간 **폭**에 관한 개선이므로
   점예측을 위로 미는 것으로는 얻을 수 없다. 다만 **시즌 단위 검정을 하지 않았고**
   사전 등록된 종점도 아니므로, 여기서는 **기술적 관찰**로만 적는다.
   λ=0.4가 피크 WIS는 가장 좋고(19.97) λ=2.0은 그보다 나쁘다(21.17) — 커버리지와 WIS가
   같은 방향이 아니라는 점도 함께 적어야 한다.

시계열은 교환가능하지 않으므로 어느 쪽도 **formal coverage guarantee를 주장하지 않는다.**
"""


def sec_model_compare(proto=PROTO):
    """§0 제안 모델(Peak-Aware PatchTST) 대 베이스라인 — 사전등록 D7."""
    # 최종판(final_compare_*)이 있으면 그것을 쓴다 — 개선 규칙(D8~D11)까지 반영된 표다.
    rk, ts = RES / f"final_compare_P1_rank.csv", RES / f"final_compare_P1_tests.csv"
    if not rk.exists():
        rk, ts = RES / f"model_compare_{proto}_rank.csv", RES / f"model_compare_{proto}_tests.csv"
    if not (rk.exists() and ts.exists()):
        return ("\n## §0 제안 모델 대 베이스라인 — (미생성: `python3 src/model_compare.py`)\n")
    R = pd.read_csv(rk, index_col=0)
    T = pd.read_csv(ts)
    cols = [c for c in ["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z",
                        "pte", "cell_win_rate"] if c in R.columns]
    prim = (T[T.metric == "mae_z"].set_index("comparator")
            [["ours", "other", "delta", "lo", "hi", "p", "p_holm", "p_tost", "seasons_ours_better"]]
            .sort_values("delta"))
    sec = (T[T.metric != "mae_z"].set_index(["metric", "comparator"])
           [["ours", "other", "delta", "p", "p_holm", "seasons_ours_better"]])
    return f"""
## §0 제안 모델(Peak-Aware PatchTST) 대 베이스라인

제안 모델 = 루트 `model.py`의 Peak-Aware PatchTST.
최종판은 `peakaware_drop3 / valsel@ens5` — 드롭아웃 0.3(D9) + 5시드 앙상블(D10) +
폴드별 검증 기준 손실 선택(D8). 개선 규칙은 **모든 딥러닝 모델에 동일하게** 적용했다.
모든 모델을 **같은 실시간 프로토콜(P1)·같은 nested 분할**로 평가했다. 종점·검정은 결과를 보기 전에
고정했다(사전등록 D7). 분석 단위는 테스트 시즌 4개이며, 시드는 시즌 안에서 평균했다.

### 모델별 성능 (시즌 평균, 주 종점 `mae_z` 오름차순)

`mae_z`: 연령군·폴드별 학습 표준편차로 나눈 MAE(낮을수록 좋음) · `cell_win_rate`: 시즌×연령 24셀 중
**제안 모델이 그 모델보다 정확했던 비율**(기술 통계, 검정 아님)

{_md(R[cols])}

### 주 종점 — 제안 모델 − 비교 모델의 `mae_z` 차이 (음수 = 제안 모델이 더 정확)

`p_holm`: 비교 모델 전체에 Holm 보정 · `p_tost`: 여백 ±0.05 SD 등가성 검정 ·
`seasons_ours_better`: 4개 시즌 중 제안 모델이 앞선 시즌 수

{_md(prim)}

### 보조 종점

{_md(sec)}
"""


def main(proto=PROTO):
    parts = [f"""# 개정판 실험 결과 (리뷰 대응)

생성: `python3 src/revised_report.py` · 주 프로토콜: **{proto}** · 기준 조건: **{REF}**

사전 등록: [preregistration.md](preregistration.md) · 변경 이력: [revision_plan.md](revision_plan.md)

> 이 문서의 모든 수치는 **보정 전용 시즌(cal)에서 결정한 작동점**으로 테스트 시즌에서 계산했다.
> 테스트 자료는 임계·보정·모델선택 어디에도 쓰이지 않았다.
"""]
    for fn in (sec_model_compare, sec_protocol, sec_losszoo, sec_synth, sec_conformal,
               sec_external, sec_strata, sec_stats, sec_dose):
        try:
            parts.append(fn() if fn.__code__.co_argcount == 0 else fn(proto))
        except Exception as e:
            parts.append(f"\n## (오류) {fn.__name__}: {type(e).__name__}: {e}\n")
    DOC.write_text("\n".join(parts))
    print(f"작성 → {DOC} ({DOC.stat().st_size} bytes)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else PROTO)
