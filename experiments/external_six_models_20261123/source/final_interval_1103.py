"""JAEHONG Major 6: 최종 PP-Former 점예측의 예측구간 coverage·WIS·폭 (시즌 × 호라이즌).

구간 규칙 (테스트를 보기 전에 두 가지로 고정)
  cell  (주분석, 원고 기존 규칙): 폴드 f·연령 a·호라이즌 h 셀의 보정 시즌 |y−ŷ|로 split-conformal 반폭
                                  (wis_eval.halfwidths rule="conf", 순위 ⌈(n+1)(1−α)⌉, n 초과 시 최대 잔차)
  pooled-age (민감도): 폴드·호라이즌별로 연령군 잔차를 학습 sd로 표준화해 합친 뒤 같은 규칙 → 반폭 × sd_a
최종 PP 점예측 = E4 pinball75 평균 × k(f,h). k도 같은 보정 시즌에서 골랐으므로 보정 시즌을 두 번 쓴다(원고에 명시).
출력: results/final_interval_1103_{season_h,summary,points}.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_1006 as V, wis_eval as W
from alarm_foldlocal_1103 import final_point, PP_POINT
from train import RES

CELL = ["fold", "age_group", "horizon", "date"]
MODELS = [PP_POINT, "lightgbm_anchor / baseline", "lightgbm_anchor_tuned@strict / baseline",
          "ridge_anchor_tuned@strict / baseline", "persistence / baseline",
          "colagnn / valsel@ens3", "lstm / valsel@ens5", "dlinear / valsel@ens5"]


def score(te, q, sd):
    y = te.y_true.values[:, None]; m = te.y_pred.values[:, None]
    lo, hi = m - q, m + q
    al = W.ALPHAS[None, :]
    IS = (hi - lo) + (2 / al) * (lo - y) * (y < lo) + (2 / al) * (y - hi) * (y > hi)
    wis = (0.5 * np.abs(y[:, 0] - m[:, 0]) + (al / 2 * IS).sum(1)) / (len(W.ALPHAS) + 0.5)
    o = pd.DataFrame(dict(wis=wis, wis_z=wis / sd))
    for lv in (0.5, 0.8, 0.95):
        j = int(np.argmin(np.abs(W.LEVELS - lv)))
        o[f"cov{int(lv*100)}"] = ((y[:, 0] >= lo[:, j]) & (y[:, 0] <= hi[:, j])).astype(float)
        o[f"wid{int(lv*100)}_z"] = 2 * q[:, j] / sd
    return o


def intervals(d, ctx, rule):
    rows = []
    cal, te = d[d.split == "cal"], d[d.split == "test"]
    for (mid, f, h), g in te.groupby(["model_id", "fold", "horizon"]):
        c = cal[(cal.model_id == mid) & (cal.fold == f) & (cal.horizon == h)]
        sd = np.array([ctx[(f, a)]["sd"] for a in g.age_group])
        if rule == "pooled-age":
            rz = (c.y_true - c.y_pred).abs() / [ctx[(f, a)]["sd"] for a in c.age_group]
            q = W.halfwidths(rz.values)[None, :] * sd[:, None]
        else:
            qa = {a: W.halfwidths((x.y_true - x.y_pred).abs().values) for a, x in c.groupby("age_group") if len(x) >= 5}
            ok = g.age_group.isin(qa).values
            g, sd = g[ok], sd[ok]
            q = np.stack([qa[a] for a in g.age_group])
        o = score(g, q, sd)
        o[CELL] = g[CELL].values; o["model_id"] = mid; o["rule"] = rule
        rows.append(o)
    return pd.concat(rows, ignore_index=True)


def main():
    d, ctx, keep, _ = V.build_common()
    d["date"] = pd.to_datetime(d.date)
    pt = final_point(ctx); pt["date"] = pd.to_datetime(pt.date)
    cols = CELL + ["split", "y_true", "y_pred", "model_id"]
    x = pd.concat([d[d.model_id.isin(MODELS)][cols], pt[cols]], ignore_index=True)
    x = x[(x.split == "cal") | ((x.split == "test") & pd.MultiIndex.from_frame(x[CELL]).isin(keep))]
    P = pd.concat([intervals(x, ctx, r) for r in ("cell", "pooled-age")], ignore_index=True)
    n = P.groupby(["rule"] + CELL).model_id.nunique()
    nm = P.groupby("rule").model_id.nunique()
    P = P.set_index(["rule"] + CELL).loc[[i for i in n.index if n[i] == nm[i[0]]]].reset_index()
    P.to_csv(RES / "final_interval_1103_points.csv", index=False)
    met = ["wis_z", "wis", "cov50", "cov80", "cov95", "wid80_z", "wid95_z"]
    SH = P.groupby(["rule", "model_id", "fold", "horizon"])[met].mean().reset_index()
    SH.to_csv(RES / "final_interval_1103_season_h.csv", index=False)
    S = P.groupby(["rule", "model_id", "fold"])[met].mean().groupby(["rule", "model_id"]).mean()
    S = S.join(P.groupby(["rule", "model_id"]).size().rename("n_points")).reset_index()
    S.to_csv(RES / "final_interval_1103_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))
    print(SH[SH.model_id == PP_POINT].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
