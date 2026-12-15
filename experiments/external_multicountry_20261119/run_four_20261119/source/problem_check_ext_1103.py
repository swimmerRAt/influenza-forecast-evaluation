"""JAEHONG 문제 확인(외부 18개 체계): problem_check_1103.py와 같은 persistence 점검을 외부 감시체계에 적용한다.

각 체계의 마지막 시즌(외부 실험의 테스트 시즌, ctx 파일)에서, 관측된 목표 주 × 호라이즌 1–4에 대해
  지연 1주(발표 지연 반영) vs 0주, 발표 주간값 vs 혼입값 (4·y_k + 3·y_{k+1})/7 을 비교한다.
척도: 체계별 학습 ILI 표준편차(sd_c, 외부 실험과 같은 값), 호라이즌 평균 → 체계 평균.
출력: results/problem_check_ext_1103.csv (체계별), 콘솔에 요약
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from external_val import country_frames
from train import RES


def main():
    ctx = pd.read_csv(Path(__file__).resolve().parents[2] / "results" / "external_corpus_final_base_nocross_ctx.csv").set_index("country")
    frames = country_frames()
    rows = []
    for c in ctx.index:
        g, _ = frames[c]
        g = g.set_index("date").sort_index()
        y = g.ili.where(g.ok)
        idx = g.index.to_series()
        consec = (idx.shift(-1) - idx) == pd.Timedelta(days=7)
        mix = ((4 * y + 3 * y.shift(-1)) / 7).where(consec & y.shift(-1).notna(), y)
        te = g.index[(g.season == ctx.loc[c, "te_season"]) & g.ok]
        sd = ctx.loc[c, "sd_c"]
        r = {}
        for lag in (1, 0):
            for name, src in (("published", y), ("mixed", mix)):
                err = []
                for h in (1, 2, 3, 4):
                    e = []
                    for d in te:
                        last = d - pd.Timedelta(weeks=h + lag)
                        if last in src.index and pd.notna(src[last]) and pd.notna(y[d]):
                            e.append(abs(src[last] - y[d]))
                    if e: err.append(np.mean(e) / sd)
                r[f"lag{lag}_{name}"] = np.mean(err) if err else np.nan
        rows.append(dict(country=c, test_season=int(ctx.loc[c, "te_season"]), **r))
    T = pd.DataFrame(rows); T.to_csv(RES / "problem_check_ext_1103.csv", index=False)
    print(T.round(3).to_string(index=False))
    m = T.mean(numeric_only=True)
    print("\nmean over systems:", m.round(3).to_dict())
    base = T.lag1_published
    for col in ("lag1_mixed", "lag0_published", "lag0_mixed"):
        print(f"{col}: lower than pipeline in {(T[col] < base).sum()}/{len(T)} systems, mean change {(T[col]-base).mean():.3f}")


if __name__ == "__main__":
    main()
