"""분석 단위 확대 시도와 그 한계 — 시즌 × 연령군 셀 (사전등록 D15).

**결론부터: 셀 단위로 표본을 늘려도 검정력은 정당하게 늘지 않는다.**

시도한 것과 왜 버렸는지
  ① 시즌 블록 부트스트랩의 p — **버린다.**
     시즌이 4개뿐이라 네 시즌의 차이가 모두 같은 부호면 어떤 재표본에서도 평균 부호가 같다.
     그러면 p는 자동으로 2/n_boot(=0.0002)가 된다. 검정력이 아니라 산식의 바닥값이다.
  ② 혼합효과모형의 p — **버린다.**
     그룹이 4개뿐이라 분산성분이 수렴하지 않는다(실측: p가 정확히 0 또는 NaN).
  ③ 셀 24개를 독립 표본처럼 쓰는 t검정 — **쓰지 않는다.**
     같은 시즌 안 연령군끼리 오차가 강하게 상관하므로 유효 표본은 4에 가깝다.

그래서 이 파일은 **기술 통계 + 정확검정만** 낸다.
  - 셀 승률(24셀 중 몇 개에서 앞섰나), 시즌 승률(4시즌 중 몇 개)
  - 시즌 단위 **부호검정**(정확 이항). 4/4의 양측 p = 0.125가 **n=4에서의 하한**이다
  - 시즌 블록 부트스트랩은 신뢰구간만 보고한다 (p는 보고하지 않는다).
    **주의: 이 CI도 4블록이라 네 시즌이 모두 같은 부호면 구간 전체가 자동으로 한쪽에 놓인다.**
    "CI가 0을 포함하지 않는다"를 유의성 근거로 쓰지 말 것. 분산을 반영한 구간은
    model_compare.py의 t 기반 CI(p와 함께 보고)를 쓴다.

n=4에서 p<0.125를 만드는 방법은 없다. 검정력이 필요하면 표본 단위를 시즌이 아닌 것으로
바꿔야 하고(예: 국가 n=18, external_pa.py), 그것이 외부 검증을 수행한 이유다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

RNG = np.random.default_rng(0)
N_BOOT = 10000


def cells(preds, ctx=None):
    """모델 × 시즌 × 연령군 셀의 mae_z (시드 평균)."""
    ctx = ctx or E._fold_ctx()
    C = E.cell_table(preds, ctx)
    C["model_id"] = C.family + " / " + C.condition
    return C.groupby(["model_id", "fold", "age_group"]).mae_z.mean().reset_index()


def compare(cell_df, ours, metric="mae_z"):
    o = cell_df[cell_df.model_id == ours].set_index(["fold", "age_group"])[metric]
    rows = []
    for other in sorted(set(cell_df.model_id) - {ours}):
        x = cell_df[cell_df.model_id == other].set_index(["fold", "age_group"])[metric]
        i = o.index.intersection(x.index)
        d = (o.loc[i] - x.loc[i]).dropna().reset_index()
        d.columns = ["fold", "age_group", "d"]
        if len(d) < 6:
            continue
        season = d.groupby("fold").d.mean()
        n_s = len(season); wins = int((season < 0).sum())
        # 시즌 단위 부호검정 (정확 이항) — n=4에서 4/4면 p=0.125가 하한
        p_sign = float(stats.binomtest(wins, n_s, 0.5).pvalue)
        # 블록 부트스트랩은 CI만 (p는 산식 바닥값이라 의미 없음)
        draws = np.array([np.mean(RNG.choice(season.values, n_s, True)) for _ in range(N_BOOT)])
        rows.append(dict(comparator=other, delta=float(season.mean()),
                         cells_better=f"{int((d.d < 0).sum())}/{len(d)}",
                         seasons_better=f"{wins}/{n_s}", p_sign=p_sign,
                         boot_lo=float(np.percentile(draws, 2.5)),
                         boot_hi=float(np.percentile(draws, 97.5))))
    return pd.DataFrame(rows)


def main(preds_path, ours, out_tag="final"):
    d = pd.read_csv(RES / preds_path, parse_dates=["date"])
    d = d[d.split.isin(["cal", "test"])]
    R = compare(cells(d), ours)
    R.to_csv(RES / f"cell_infer_{out_tag}.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    print(f"=== 셀·시즌 일관성 (기준 {ours}) — p는 시즌 부호검정, n=4의 하한은 0.125 ===")
    print(R.sort_values("delta").round(4).to_string(index=False))
    return R


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "final")
