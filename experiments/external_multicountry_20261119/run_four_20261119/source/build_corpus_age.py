"""설계 A 코퍼스: 기존 pretrain_multi.csv + 유럽 연령별 계열 (docs/protocol_1010_corpus_seeds.md §1).

규칙 — 기존 국가 총계 행과 같게 만든다.
  - 같은 국가 총계의 주간 격자(날짜)를 그대로 쓰고 연령별 ILI 를 날짜로 붙인다(없는 주는 NaN).
  - 검출률은 같은 국가 총계의 코퍼스 값(이미 변환된 값)을 복사한다. 원자료에서 연령별 검출률 = 국가 검출률.
  - 파생 피처는 data_prep 규칙: days_since_peak(12주), delta_ili, ili_lag1–3, 검출률 lag1–2. 기온 피처 NaN.
  - valid = ili 와 ili_lag3 가 모두 있음. 자료가 2022-06 이후라 코로나 억제기 창과 겹치지 않는다(아래에서 확인).
  - ILI 는 원단위 그대로 둔다. 폴드별 분위 사상(train._rescale_to_fold)이 계열마다 다시 맞춘다.
출력: data/panel/pretrain_multi_age.csv — 기존 총계 행(country='국가') + 연령별 행(country='국가|연령')
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import days_since_peak, covid_mask, _iso

BASE = Path(__file__).resolve().parent.parent
AGES = ["0-4", "5-14", "15-64", "65+"]
OUT = BASE / "data" / "panel" / "pretrain_multi_age.csv"


def main():
    base = pd.read_csv(BASE / "data" / "panel" / "pretrain_multi.csv", parse_dates=["date"])
    src = pd.read_csv(BASE / "database" / "multicountry_ili_weekly.csv", parse_dates=["date"])
    cols = base.columns.tolist()
    parts, rep = [base], []
    for c in sorted(base.country.unique()):
        tot = base[base.country == c].sort_values("date").reset_index(drop=True)
        for a in AGES:
            s = src[(src.country == c) & (src.age_group == a)][["date", "ili"]].sort_values("date")
            if s.empty:
                continue
            assert s.date.is_unique, (c, a)
            outside = sorted(set(s.date) - set(tot.date))
            g = tot[["date", "detection_rate"]].merge(s, on="date", how="left")
            g = _iso(g)
            g["week_sin"] = np.sin(2 * np.pi * g["iso_week"] / 52.0)
            g["week_cos"] = np.cos(2 * np.pi * g["iso_week"] / 52.0)
            g["days_since_peak"] = days_since_peak(g["ili"].to_numpy(float))
            g["delta_ili"] = g["ili"].diff()
            for L in (1, 2, 3):
                g[f"ili_lag{L}"] = g["ili"].shift(L)
            for L in (1, 2):
                g[f"detection_rate_lag{L}"] = g["detection_rate"].shift(L)
            for k in ("avg_temp", "temp_range", "avg_temp_lag1", "avg_temp_lag2"):
                g[k] = np.nan
            g["valid"] = g["ili"].notna() & g["ili_lag3"].notna()
            n_cov = int((g["valid"] & covid_mask(g).values).sum())
            assert n_cov == 0, (c, a, n_cov)
            g["country"] = f"{c}|{a}"
            parts.append(g[cols])
            rep.append(dict(series=f"{c}|{a}", rows=len(g), valid=int(g["valid"].sum()),
                            age_rows=len(s), outside_total_grid=len(outside),
                            start=g.date.min().date(), end=g.date.max().date()))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT, index=False)
    R = pd.DataFrame(rep)
    print(R.to_string(index=False))
    print(f"\n연령별 계열 {len(R)}개, 연령별 valid 주 {int(R.valid.sum())}, 총계 valid 주 {int(base.valid.sum())}")
    print(f"총계 격자 밖 연령별 행(버려짐): {int(R.outside_total_grid.sum())}")
    print(f"저장 → {OUT} ({len(out)} rows, 계열 {out.country.nunique()}개)")


if __name__ == "__main__":
    main()
