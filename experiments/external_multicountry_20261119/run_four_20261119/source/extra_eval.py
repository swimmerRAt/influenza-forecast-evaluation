"""사전 지정 밖 추가 비교 — 현행 공통 평가점(D27, 3,941점) 위에서 평가 (리뷰 대응 R2·R5, 2026-10-02).

대상
  fm   시계열 파운데이션 모델 zero-shot (D26 예측 results/_fm_parts/, 미세조정 없음)
       주 조건 = 'zeroshot'(발표 이력 전체, 결측 NaN) — D26에서 결과 확인 전에 정한 주 조건.
       나머지 문맥 조건(zeroshot_drop, zeroshot_L16)은 민감도로만 출력한다.
  pre  사전학습 대조군 lstm_pre·dlinear_pre (pretrain_ctl.py), 시드 앙상블 + 폴드별 검증 손실 선택

규칙
  · 공통 평가점은 rank_p1b._common_keep 그대로(사전 지정 비교군 + 제안 모델). 추가 모델은
    그 점을 **모두 산출해야** 하며(확인), 점 집합을 바꾸지 않는다 → 표 III·IV 수치 불변.
  · 쌍대 검정은 시즌 단위 t검정(n=4). 추가 모델끼리 Holm(사전 지정 23개 집합과 섞지 않는다).
출력  results/extra_eval_table.csv, results/extra_eval_tests.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, model_compare as MC
from train import RES

PROTO = "P1b_realtime"
CELL = ["fold", "age_group", "horizon", "date"]
OURS, RIDGE = R.OURS, "ridge_anchor_tuned / baseline"
REF = {OURS: "PP-Former", RIDGE: "Ridge-AT", "lightgbm_anchor_tuned / baseline": "GBM-AT",
       "lstm / valsel@ens5": "LSTM", "dlinear / valsel@ens5": "DLinear",
       "persistence / baseline": "Persistence"}
FM_FILES = ("chronos_bolt", "moirai")
FM_MAIN = {"chronos_bolt / zeroshot": "Chronos-Bolt (zero-shot)",
           "moirai / zeroshot": "Moirai 1.1-R (zero-shot)"}
PRE = {"lstm_pre / valsel@ens5": "LSTM, with pretraining",
       "dlinear_pre / valsel@ens5": "DLinear, with pretraining"}


def load_fm():
    fm = pd.concat([pd.read_csv(RES / "_fm_parts" / f"preds_{m}.csv") for m in FM_FILES],
                   ignore_index=True)
    fm["date"] = R._dates(fm.date)
    fm = fm[fm.split.isin(["cal", "test"])].copy()
    fm["model_id"] = fm.family + " / " + fm.condition
    return fm[R.KEYS + ["date", "y_true", "y_pred", "model_id"]]


def load_pre(ctx):
    fs = sorted(RES.glob(f"preds_pretrainctl_{PROTO}_*.csv"))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["date"] = R._dates(d.date)
    d = d[d.split.isin(["val", "cal", "test"])]
    # 손실 조건마다 시드 0–4가 다 있어야 한다 (기존 비교군과 같은 앙상블 크기)
    ns = d.groupby(["family", "condition"]).seed.nunique()
    full = ns[ns == 5].index
    miss = ns[ns < 5]
    if len(miss):
        print("시드 미완 조건(제외):", miss.to_dict())
    d = d.set_index(["family", "condition"]).loc[full].reset_index()
    e = R._ensemble(d)
    pick = R._val_select(e, ctx)
    print("폴드별 검증 선택:\n", pick.pivot(index="family", columns="fold", values="selected"))
    sel = e.merge(pick[["family", "fold", "selected"]], on=["family", "fold"])
    got = sel[sel.condition == sel.selected].drop(columns="selected").copy()
    got["condition"] = "valsel@ens5"
    got["model_id"] = got.family + " / " + got.condition
    return got[R.KEYS + ["date", "y_true", "y_pred", "model_id"]]


def main():
    out, pick, ctx = R.build(PROTO)
    te = out[out.split == "test"]
    keep = R._common_keep(te[te.model_id.isin(R._full_season_models(te))])
    print("공통 평가점", len(keep))
    extra = [load_fm()]
    p = load_pre(ctx)
    if p is not None:
        extra.append(p)
    ex = pd.concat(extra, ignore_index=True)
    allm = pd.concat([out[out.model_id.isin(REF)], ex], ignore_index=True)

    # 추가 모델이 공통점을 전부 덮는지 확인
    tt = allm[allm.split == "test"]
    cov = tt[pd.MultiIndex.from_frame(tt[CELL]).isin(keep)].groupby("model_id").size()
    print("공통점 커버리지:\n", cov.to_string())
    ids = [m for m in cov.index if cov[m] == len(keep)]
    lost = sorted(set(cov.index) - set(ids))
    if lost:
        print("공통점을 다 못 덮어 제외:", lost)

    mask = pd.MultiIndex.from_frame(allm[CELL]).isin(keep)
    d_c = allm[allm.model_id.isin(ids) & ((allm.split != "test") | mask)].copy()
    d_c["seed"] = 0
    M = MC.season_metrics(d_c, ctx)
    cols = ["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pte"]
    T = M.groupby("model_id")[cols].mean().sort_values("mae_z")
    names = {**REF, **FM_MAIN, **PRE}
    T.insert(0, "display", [names.get(m, m) for m in T.index])
    T.to_csv(RES / "extra_eval_table.csv")
    pd.set_option("display.width", 220)
    print(T.round(3).to_string())

    # 쌍대 검정: 추가 모델 vs PP-Former, vs Ridge-AT (시즌 단위)
    S = M.set_index(["model_id", "fold"])
    rows = []
    for m in [x for x in ids if x in FM_MAIN or x in PRE or "/ zeroshot" in x]:
        for ref in (OURS, RIDGE, "lstm / valsel@ens5", "dlinear / valsel@ens5"):
            if ref not in ids:
                continue
            if ref.startswith(("lstm", "dlinear")) and not m.startswith(ref.split(" /")[0] + "_pre"):
                continue
            for k in ("mae_z", "rec_mfar", "auc_cell"):
                a, b = S.loc[m][k], S.loc[ref][k]
                diff = a - b
                better = (diff < 0) if k == "mae_z" else (diff > 0)
                lo, hi = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
                rows.append(dict(model=names.get(m, m), model_id=m, ref=names.get(ref, ref), metric=k,
                                 delta=diff.mean(), lo=lo, hi=hi, p=stats.ttest_rel(a, b).pvalue,
                                 better=f"{int(better.sum())}/{len(diff)}"))
    Rt = pd.DataFrame(rows)
    main_ids = set(FM_MAIN) | set(PRE)
    Rt["p_holm"] = np.nan
    for (ref, k), g in Rt[Rt.model_id.isin(main_ids)].groupby(["ref", "metric"]):
        Rt.loc[g.index, "p_holm"] = multipletests(g.p, method="holm")[1]
    Rt.to_csv(RES / "extra_eval_tests.csv", index=False)
    print(Rt[Rt.metric == "mae_z"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
