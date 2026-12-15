"""JAEHONG 문제 확인: 주간값 구성 오류(D11, 다음 주 3/7 혼입)와 발표 지연 무시가 보고 정확도를 얼마나 부풀리는가.

학습이 없는 persistence(마지막 가용 값)로, 정확한 KDCA 주간 발표값 패널에서 옛 패널의 혼입을 재현한다.
  혼입 계열 x̃_k = (4·y_k + 3·y_{k+1}) / 7  (다음 주가 연속한 주일 때만; 아니면 y_k)
  지연: P1b = 원점 t에서 t−1까지 사용, P0 = t까지 사용
  입력/목표 조합: 정확/정확, 혼입/정확, 혼입/혼입(옛 패널 그대로)
평가점: 주 비교의 4,690개 공통점, sMAE(셀 → 시즌 → 4시즌 평균).
출력: results/problem_check_1103.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_1006 as V
from train import RES

BASE = Path(__file__).resolve().parent.parent


def main():
    _, ctx, keep, _ = V.build_common()
    p = pd.read_csv(BASE / "data/panel/kr_weekly_panel.csv", parse_dates=["date"], dtype={"age_group": str})
    rows = []
    for a, g in p.groupby("age_group"):
        g = g.sort_values("date").set_index("date"); y = g.ili
        idx = g.index.to_series()
        consec = (idx.shift(-1) - idx) == pd.Timedelta(days=7)
        mix = ((4 * y + 3 * y.shift(-1)) / 7).where(consec, y)
        rows.append(pd.DataFrame(dict(age_group=a, date=y.index, y=y.values, mix=mix.values)))
    s = pd.concat(rows).set_index(["age_group", "date"])
    pts = pd.DataFrame(list(keep), columns=["fold", "age_group", "horizon", "date"])
    pts["date"] = pd.to_datetime(pts.date)
    out = []
    for proto, lag in (("P1b_realtime", 1), ("P0_hindcast", 0)):
        for name, src, tgt in (("published inputs, published targets", "y", "y"),
                               ("mixed inputs, published targets", "mix", "y"),
                               ("mixed inputs, mixed targets", "mix", "mix")):
            r = []
            for q in pts.itertuples():
                last = q.date - pd.Timedelta(weeks=int(q.horizon) + lag)
                try:
                    f, t = s.loc[(q.age_group, last), src], s.loc[(q.age_group, q.date), tgt]
                except KeyError:
                    continue
                if pd.isna(f) or pd.isna(t): continue
                r.append((q.fold, q.age_group, q.horizon, abs(f - t) / ctx[(q.fold, q.age_group)]["sd"]))
            r = pd.DataFrame(r, columns=["fold", "age", "h", "ae"])
            sm = r.groupby(["fold", "age", "h"]).ae.mean().groupby("fold").mean()
            out.append(dict(protocol=proto, construction=name, n=len(r), sMAE=sm.mean(),
                            **{f"sMAE_{f}": v for f, v in sm.items()}))
    T = pd.DataFrame(out); T.to_csv(RES / "problem_check_1103.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
