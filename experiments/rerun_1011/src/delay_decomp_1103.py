"""JAEHONG Major 4: 발표 지연 효과를 같은 평가점에서 분리하고, 예측 제공률을 보고한다.

모델마다 P0(hindcast, 지연 없음)과 P1b(주 프로토콜, ILI·검출률 1주 지연) 예측을 모두 가진 비교군을 쓴다.
  own        : 각 프로토콜이 자기 평가점에서 낸 sMAE (원고 VI-D의 기존 방식)
  common     : 같은 모델의 P0·P1b가 모두 예측한 (폴드, 연령군, 호라이즌, 타깃 주)에서의 sMAE
  분해       : Δown = Δcommon(지연 효과) + [Δown − Δcommon](평가점 구성 효과)
  제공률     : 예측한 (연령군, 호라이즌, 타깃 주) / 테스트 시즌의 관측 타깃 주 × 7 × 4
sMAE: 셀(폴드×연령×호라이즌) MAE / 폴드 학습 ILI sd → 시즌 내 셀 평균 → 4시즌 평균. 시드는 먼저 평균.
출력: results/delay_decomp_1103.csv, delay_decomp_1103_season.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E, dataset as D
from splits import make_folds
from train import RES

KEY = ["fold", "age_group", "horizon", "date"]


def load(proto):
    b = pd.read_csv(RES / f"preds_baselines_{proto}.csv", usecols=KEY + ["model", "split", "y_true", "y_pred"])
    l = pd.read_csv(RES / f"preds_losszoo_{proto}.csv",
                    usecols=KEY + ["family", "condition", "split", "y_true", "y_pred", "seed"])
    l = l[l.condition == "A_mse"].rename(columns={"family": "model"}).drop(columns="condition")
    d = pd.concat([b, l], ignore_index=True)
    d = d[d.split == "test"]
    d["date"] = pd.to_datetime(d.date, format="mixed").dt.normalize()
    return d.groupby(["model"] + KEY, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))


def smae(g, ctx):
    g = g.assign(ae=(g.y_pred - g.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(g.fold, g.age_group)])
    s = g.groupby(["fold", "age_group", "horizon"]).ae.mean().groupby("fold").mean()
    return s


def denominators():
    p = pd.read_csv(D.PANEL, parse_dates=["date"], dtype={"age_group": str})
    rows = {}
    for f in make_folds(nested=True):
        if f.fold_id not in ("F2", "F3", "F4", "F5"): continue
        x = p[(p.season == f.test_season) & p.observed & ~p.covid_masked & p.ili.notna()]
        rows[f.fold_id] = len(x) * 4          # 연령군 × 타깃 주 × 호라이즌 4
    return rows


def main():
    ctx = E._fold_ctx()
    p0, p1 = load("P0_hindcast"), load("P1b_realtime")
    den = denominators(); tot = sum(den.values())
    models = sorted(set(p0.model) & set(p1.model))
    out, seas = [], []
    for m in models:
        a, b = p0[p0.model == m], p1[p1.model == m]
        if a.fold.nunique() < 4 or b.fold.nunique() < 4: continue
        common = a.merge(b[KEY], on=KEY)[KEY]
        ac, bc = a.merge(common, on=KEY), b.merge(common, on=KEY)
        s = dict(own_P0=smae(a, ctx), own_P1b=smae(b, ctx), common_P0=smae(ac, ctx), common_P1b=smae(bc, ctx))
        r = {k: float(v.mean()) for k, v in s.items()}
        r.update(model=m, n_P0=len(a), n_P1b=len(b), n_common=len(common),
                 coverage_P0=len(a) / tot, coverage_P1b=len(b) / tot,
                 delta_own=r["own_P1b"] - r["own_P0"], delay_effect_common=r["common_P1b"] - r["common_P0"])
        r["pointset_effect"] = r["delta_own"] - r["delay_effect_common"]
        dd = (s["common_P1b"] - s["common_P0"])
        r["delay_common_min_season"], r["delay_common_max_season"] = float(dd.min()), float(dd.max())
        out.append(r)
        for f in s["own_P0"].index:
            seas.append(dict(model=m, fold=f, **{k: float(v.get(f, np.nan)) for k, v in s.items()}))
    T = pd.DataFrame(out).sort_values("delay_effect_common")
    cols = ["model", "own_P0", "own_P1b", "delta_own", "common_P0", "common_P1b", "delay_effect_common",
            "pointset_effect", "delay_common_min_season", "delay_common_max_season",
            "n_P0", "n_P1b", "n_common", "coverage_P0", "coverage_P1b"]
    T[cols].to_csv(RES / "delay_decomp_1103.csv", index=False)
    pd.DataFrame(seas).to_csv(RES / "delay_decomp_1103_season.csv", index=False)
    print("available target points (test, 4 seasons):", den, tot)
    pd.set_option("display.width", 250)
    print(T[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
