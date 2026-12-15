"""제안 모델 + 트리/선형 베이스라인 결합 (사전등록 D11).

  pred = w · 제안모델 + (1 − w) · 베이스라인,   w ∈ {0, 0.1, …, 1.0}

w는 **폴드별 검증(tune) 시즌 mae_z**로만 고른다. 테스트는 선택에 관여하지 않는다.
베이스라인의 검증 예측은 train만으로 적합한 모델(`*@valfit`)에서 가져온다 —
본 예측은 train+val 적합이라 그 val 예측은 자기 학습 데이터이기 때문이다.

결과는 단독 제안 모델·단독 베이스라인과 함께 같은 표에 싣는다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

KEYS = ["fold", "age_group", "horizon", "target_idx", "split"]
GRID = np.round(np.arange(0, 1.01, 0.1), 2)
PARTNERS = ["lightgbm_anchor_tuned", "ridge_anchor_tuned"]


def _ours(proto, ours_family, ours_cond):
    f = RES / f"preds_improve_{proto}_final.csv"
    d = pd.read_csv(f, parse_dates=["date"])
    d = d[(d.family == ours_family) & (d.condition == ours_cond)]
    if len(d) == 0:
        raise SystemExit(f"{ours_family}/{ours_cond} 예측 없음 — improve.py 먼저 실행")
    return d[KEYS + ["y_true", "y_pred", "date"]].rename(columns={"y_pred": "p_ours"})


def _base(proto, name):
    b = pd.read_csv(RES / f"preds_baselines_{proto}.csv", parse_dates=["date"])
    main = b[(b.model == name) & b.split.isin(["cal", "test"])]
    val = b[b.model == f"{name}@valfit"]          # train만 적합한 검증 예측
    d = pd.concat([main, val], ignore_index=True)
    return d[KEYS + ["y_pred"]].rename(columns={"y_pred": "p_base"})


def blend(proto="P1_realtime", ours_family="peakaware_drop3", ours_cond="valsel@ens5"):
    ctx = E._fold_ctx()
    O = _ours(proto, ours_family, ours_cond)
    out, picks = [], []
    for name in PARTNERS:
        B = _base(proto, name)
        m = O.merge(B, on=KEYS, how="inner")
        m["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(m.fold, m.age_group)]
        for fold, g in m.groupby("fold"):
            v = g[g.split == "val"]
            if len(v) == 0:
                print(f"  !! {name} {fold}: 검증 예측 없음 — 건너뜀"); continue
            sc = {w: float((((w * v.p_ours + (1 - w) * v.p_base) - v.y_true).abs() / v.sd).mean())
                  for w in GRID}
            w = min(sc, key=sc.get)
            picks.append(dict(partner=name, fold=fold, w=w, val_mae_z=sc[w],
                              val_mae_z_w1=sc[1.0], val_mae_z_w0=sc[0.0]))
            t = g[g.split.isin(["cal", "test"])].copy()
            t["y_pred"] = np.clip(w * t.p_ours + (1 - w) * t.p_base, 0, None)
            # 조건명에 w를 넣으면 폴드마다 다른 모델로 집계돼 시즌 1개짜리 비교가 된다.
            # 결합은 **하나의 모델**(폴드별로 w를 고르는 규칙)이므로 조건명을 고정한다.
            t["family"] = f"blend_{name}"; t["condition"] = "blend"; t["w"] = w
            out.append(t)
    P = pd.DataFrame(picks)
    print("=== 폴드별 결합 가중치 (검증 시즌에서 선택; w=1이면 제안 모델 단독) ===")
    print(P.round(4).to_string(index=False))
    P.to_csv(RES / f"blend_weights_{proto}.csv", index=False)
    d = pd.concat(out, ignore_index=True)
    d["seed"] = 0
    d = d[KEYS + ["date", "y_true", "y_pred", "family", "condition", "seed", "w"]]
    p = RES / f"preds_blend_{proto}.csv"
    d.to_csv(p, index=False)
    print(f"저장 → {p.name} ({len(d)} rows)")
    return d


def compare(proto="P1_realtime", ours_family="peakaware_drop3", ours_cond="valsel@ens5"):
    """결합 vs 단독 제안 모델 vs 단독 베이스라인 — 시즌 단위 비교."""
    import model_compare as MC
    ctx = E._fold_ctx()
    bl = pd.read_csv(RES / f"preds_blend_{proto}.csv", parse_dates=["date"])
    im = pd.read_csv(RES / f"preds_improve_{proto}_final.csv", parse_dates=["date"])
    im = im[(im.family == ours_family) & (im.condition == ours_cond)]
    bs = pd.read_csv(RES / f"preds_baselines_{proto}.csv", parse_dates=["date"])
    bs = bs[bs.model.isin(PARTNERS)].assign(family=lambda x: x.model, condition="baseline")
    cols = KEYS + ["date", "y_true", "y_pred", "family", "condition", "seed"]
    d = pd.concat([bl[cols], im[cols], bs[cols]], ignore_index=True)
    d = d[d.split.isin(["cal", "test"])]
    d["model_id"] = d.family + " / " + d.condition
    M = MC.season_metrics(d, ctx)
    M.to_csv(RES / f"blend_compare_{proto}_season.csv", index=False)
    rank = M.groupby("model_id").mean(numeric_only=True).sort_values(MC.PRIMARY)
    rank.to_csv(RES / f"blend_compare_{proto}_rank.csv")
    ours_id = f"{ours_family} / {ours_cond}"
    R = MC.compare(M, ours_id)
    R.to_csv(RES / f"blend_compare_{proto}_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n=== 모델별 시즌 평균 (mae_z 오름차순) ===")
    print(rank[["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pte"]]
          .round(4).to_string())
    print(f"\n=== 주 종점 mae_z: {ours_id} − 비교 (음수 = 제안 모델 단독이 더 정확) ===")
    print(R[R.metric == MC.PRIMARY][["comparator", "ours", "other", "delta", "p", "p_holm",
                                     "seasons_ours_better"]].round(4).to_string(index=False))
    return M, R


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else "P1_realtime"
    fam = sys.argv[2] if len(sys.argv) > 2 else "peakaware_drop3"
    cond = sys.argv[3] if len(sys.argv) > 3 else "valsel@ens5"
    blend(proto, fam, cond)
    compare(proto, fam, cond)
