"""JAEHONG Major 6 (추론 부분): TOST 결과 보고 + 32주 이동블록 부트스트랩 설정·민감도.

(1) TOST: 최종 PP-Former vs 23개 비교군, 여백 ±0.05 sMAE(사전 등록), 4시즌 대응 t 기반 (results/final_1012_compare.csv).
(2) 동결 홀드아웃 P1(2026-01-19~08-24, 26-system 동결 모델) PP − 비교군 sMAE 차의 부트스트랩:
    재표집 단위 = 타깃 주 블록(그 주의 7개 연령군 × 4개 호라이즌 오차를 함께 끌어온다),
    블록 길이 {1, 2, 4(주분석), 8}주, 반복 2000회, 시드 0. 통계량 = 셀(연령×호라이즌) 평균 후 셀 평균.
출력: results/inference_1103_tost.csv, inference_1103_block_sens.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import RES

PP = "PP-Former"


def boot(te, b, block, B=2000, seed=0):
    piv = te.pivot_table(index=["date", "age_group", "horizon"], columns="model", values="ae_z")[[PP, b]].dropna()
    diff = (piv[PP] - piv[b]).rename("d").reset_index()
    weeks = np.sort(diff.date.unique()); n = len(weeks)
    by_w = {w: g for w, g in diff.groupby("date")}
    rng = np.random.default_rng(seed); starts = np.arange(n - block + 1); out = []
    for _ in range(B):
        pick = np.concatenate([weeks[s:s + block] for s in rng.choice(starts, int(np.ceil(n / block)))])[:n]
        x = pd.concat([by_w[w] for w in pick])
        out.append(x.groupby(["age_group", "horizon"]).d.mean().mean())
    point = diff.groupby(["age_group", "horizon"]).d.mean().mean()
    return point, *np.percentile(out, [2.5, 97.5])


def main():
    c = pd.read_csv(RES / "final_1012_compare.csv")
    T = c[["comparator", "delta", "lo", "hi", "p", "p_holm", "p_tost", "seasons_ours_better"]].copy()
    T["equivalent_at_0.05"] = T.p_tost < 0.05
    T.sort_values("delta").to_csv(RES / "inference_1103_tost.csv", index=False)
    print(T.sort_values("delta").round(3).to_string(index=False))

    d = pd.read_csv(RES / "prospective" / "preds_prospective.csv", parse_dates=["date"])
    from prospective_score import score, ctx_f5
    S, te = score(d, ctx_f5())
    te = te[te.seg == "P1"]
    rows = []
    for b in sorted(set(te.model) - {PP}):
        for bl in (1, 2, 4, 8):
            pt, lo, hi = boot(te, b, bl)
            rows.append(dict(comparator=b, block_weeks=bl, delta=pt, ci_lo=lo, ci_hi=hi, n_weeks=te.date.nunique()))
    R = pd.DataFrame(rows); R.to_csv(RES / "inference_1103_block_sens.csv", index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
