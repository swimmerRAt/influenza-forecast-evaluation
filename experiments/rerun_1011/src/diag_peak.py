"""정점 오차의 기제 진단 (2026-10-10). 새 학습 없음.

가설: anchored decoding 은 예측 '수준'(마지막 발표값 + 변화량)이 학습 범위를 넘게 하지만,
네트워크가 내는 '변화량'은 학습에서 본 변화량 범위에 갇히고 크게 수축된다.
→ 처음 보는 큰 상승에서 정점을 낮게 예측한다. 선형 모델(Ridge-AT)은 변화량이 입력에 비례해 커진다.

비교: 폴드별 재선택 PP-Former, Ridge-AT@strict, GBM-AT@strict (공통 3,941점, 테스트).
변화량 = 목표 주 ILI − 원점의 마지막 발표값 y(τ−h−1). 진단 전용.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import RES
from dataset import FoldData, AGE_GROUPS
from splits import make_folds
import protocol as P

PP, RID, GBM = "pp_strict_S1 / strict", "ridge_anchor_tuned@strict / baseline", "lightgbm_anchor_tuned@strict / baseline"
MODELS = {PP: "PP-Former", RID: "Ridge-AT", GBM: "GBM-AT"}


def anchors_and_train_changes():
    """(fold, age) → 시계열 y, 학습 창의 호라이즌별 최대 변화량."""
    lm = P.lag_map_of("P1b_realtime")
    Y, TR = {}, {}
    for f in make_folds(nested=True):
        for a in AGE_GROUPS:
            fd = FoldData(f, a, seq_len=16, lag_map=lm)
            Y[(f.fold_id, a)] = fd.y
            o, X, Yw = fd.windows("train")
            last = X[:, -1, fd.features.index("ili")]
            ch = Yw - last[:, None]                       # (N, H) 학습 변화량
            TR[(f.fold_id, a)] = dict(max_up=np.nanmax(ch, 0), sd=np.nanstd(ch, 0))
    return Y, TR


def main():
    import eval_ext as E
    ctx = E._fold_ctx()
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if cache is not None and cache.exists():
        te = pd.read_pickle(cache)
    else:
        import eval_1006 as V
        d, ctx, keep, s1 = V.build_common()
        te = d[(d.split == "test") & d.model_id.isin(MODELS)].copy()
        if cache is not None:
            te.to_pickle(cache)
    Y, TR = anchors_and_train_changes()
    te["last"] = [Y[(f, a)][int(t) - int(h) - 1] for f, a, t, h in zip(te.fold, te.age_group, te.target_idx, te.horizon)]
    te["act_ch"] = te.y_true - te["last"]
    te["pred_ch"] = te.y_pred - te["last"]
    te["tr_max_up"] = [TR[(f, a)]["max_up"][int(h) - 1] for f, a, h in zip(te.fold, te.age_group, te.horizon)]
    te["tr_sd"] = [TR[(f, a)]["sd"][int(h) - 1] for f, a, h in zip(te.fold, te.age_group, te.horizon)]
    te["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(te.fold, te.age_group)]
    te["z"] = (te.y_pred - te.y_true).abs() / te.sd
    w = te.pivot_table(index=["fold", "age_group", "horizon", "date"], columns="model_id",
                       values=["pred_ch", "z"])
    w.columns = [f"{a}|{b}" for a, b in w.columns]
    base = te.drop_duplicates(["fold", "age_group", "horizon", "date"]).set_index(
        ["fold", "age_group", "horizon", "date"])[["act_ch", "tr_max_up", "tr_sd", "y_true", "last", "sd"]]
    w = base.join(w)
    out = {}

    # ① 상승 폭 구간별: 실제 변화량(학습 변화량 SD 단위)이 클수록 예측 변화량은 얼마나 따라오나
    w["act_k"] = w.act_ch / w.tr_sd
    bins = [-np.inf, 0, 1, 2, 3, 5, np.inf]
    labels = ["하강(<0)", "0–1SD", "1–2SD", "2–3SD", "3–5SD", ">5SD"]
    w["bin"] = pd.cut(w.act_k, bins, labels=labels)
    rows = []
    for b, g in w.groupby("bin", observed=True):
        r = {"상승폭(학습 변화량 SD)": b, "n": len(g), "실제 변화량 평균": round(g.act_ch.mean(), 2)}
        for m, nm in MODELS.items():
            r[f"{nm} 예측 변화량"] = round(g[f"pred_ch|{m}"].mean(), 2)
            r[f"{nm} 추종률"] = round(g[f"pred_ch|{m}"].mean() / g.act_ch.mean(), 2) if g.act_ch.mean() > 0 else None
        rows.append(r)
    out["by_rise_bin"] = rows

    # ② 처음 보는 상승: 실제 변화량이 학습 최대 상승을 넘는 점
    un = w[w.act_ch > w.tr_max_up]
    out["unseen_rise"] = {"n": int(len(un)), "실제 변화량 평균": round(float(un.act_ch.mean()), 2)}
    for m, nm in MODELS.items():
        out["unseen_rise"][nm] = dict(
            예측변화량평균=round(float(un[f"pred_ch|{m}"].mean()), 2),
            추종률=round(float(un[f"pred_ch|{m}"].mean() / un.act_ch.mean()), 3),
            학습최대상승초과예측비율=round(float((un[f"pred_ch|{m}"] > un.tr_max_up).mean()), 3),
            sMAE=round(float(un[f"z|{m}"].mean()), 3))
    # 모든 점에서 예측 변화량이 학습 최대 상승을 넘은 비율 (모델이 '처음 보는 상승'을 낼 수 있는가)
    out["pred_exceeds_train_max_rise_all"] = {
        nm: round(float((w[f"pred_ch|{m}"] > w.tr_max_up).mean()), 4) for m, nm in MODELS.items()}

    # ③ 정점 주의 오차를 '수준 오차'로 분해: 정점 주 = 셀 안에서 실제 최대 주
    pk = w.reset_index()
    idx = pk.groupby(["fold", "age_group", "horizon"]).y_true.idxmax()
    pk = pk.loc[idx]
    out["at_peak_week"] = {"n_cells": int(len(pk)),
                           "실제 변화량 평균": round(float(pk.act_ch.mean()), 2)}
    for m, nm in MODELS.items():
        out["at_peak_week"][nm] = dict(
            예측변화량평균=round(float(pk[f"pred_ch|{m}"].mean()), 2),
            추종률=round(float(pk[f"pred_ch|{m}"].mean() / pk.act_ch.mean()), 3),
            sMAE=round(float(pk[f"z|{m}"].mean()), 3))
    # 호라이즌별 정점 주 추종률
    hz = {}
    for h, g in pk.groupby("horizon"):
        hz[int(h)] = {nm: round(float(g[f"pred_ch|{m}"].mean() / g.act_ch.mean()), 3) for m, nm in MODELS.items()}
    out["at_peak_week_follow_by_h"] = hz

    (RES / "diag1010_peak_mechanism.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "by_rise_bin"}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
