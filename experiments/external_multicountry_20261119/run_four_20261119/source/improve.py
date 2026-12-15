"""재학습 없는 개선 규칙 — 시드 앙상블 + 폴드별 검증 기준 손실 선택 (사전등록 D8).

규칙 (모든 딥러닝 모델에 동일)
  ens3    시드 예측의 평균
  valsel  폴드마다 **그 폴드의 검증(tune) 시즌** mae_z가 가장 낮은 손실 조건을 고르고,
          같은 폴드의 cal·test 예측에 적용한다. 테스트 시즌은 선택에 쓰지 않는다.

출력
  results/preds_improve_{proto}.csv        family / condition ∈ {A_mse@ens3, valsel@ens3}
  results/improve_valsel_{proto}.csv       폴드별로 어떤 손실이 선택됐는지 (검증 점수 포함)

주의 — 검증 시즌은 조기종료에도 쓰였으므로 검증 점수는 낙관적이다. 선택에만 쓰고
성능 추정치로 보고하지 않는다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
from train import RES

DL = ["peakaware", "dlinear", "nlinear", "lstm", "gru", "patchtst_vanilla"]
# 검증으로 채택된 최종 설정.
#   D9  드롭아웃 0.3            (기각: ema, ema_drop3)
#   D14 + 진폭 증강 0.75·1.5배  (기각: log, log_amp) — 진폭 스트레스 검증에서 선택
FINAL = "peakaware_d3_amp"
PREV = "peakaware_drop3"          # 직전 단계 — 비교 대상으로 남긴다
KEYS = ["family", "condition", "fold", "age_group", "horizon", "target_idx", "split"]


def load(proto, final=False):
    fams = DL + ([FINAL, PREV] if final else [])
    parts = []
    for f in sorted(RES.glob(f"preds_losszoo_{proto}*.csv")):
        d = pd.read_csv(f, parse_dates=["date"])
        parts.append(d[d.family.isin(fams)])
    return pd.concat(parts, ignore_index=True)


def ensemble(d):
    """시드 평균. 모든 시드가 갖춰진 행만 남긴다 (일부 시드 누락 시 편향 방지)."""
    n_seed = d.groupby(["family", "condition"]).seed.nunique()
    g = d.groupby(KEYS).agg(date=("date", "first"), y_true=("y_true", "first"),
                            y_pred=("y_pred", "mean"), k=("seed", "nunique")).reset_index()
    full = g.apply(lambda r: r.k == n_seed[(r.family, r.condition)], axis=1)
    return g[full].drop(columns="k")


def val_select(e, ctx):
    v = e[e.split == "val"].copy()
    v["ae_z"] = (v.y_pred - v.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(v.fold, v.age_group)]
    s = v.groupby(["family", "fold", "condition"]).ae_z.mean().reset_index()
    order = {c: i for i, c in enumerate(e.condition.drop_duplicates())}
    s["ord"] = s.condition.map(order)
    pick = s.sort_values(["family", "fold", "ae_z", "ord"]).groupby(["family", "fold"]).head(1)
    return pick.rename(columns={"condition": "selected", "ae_z": "val_mae_z"}).drop(columns="ord")


def main(proto="P1_realtime", final=False):
    ctx = E._fold_ctx()
    d = load(proto, final)
    e = ensemble(d)
    pick = val_select(e, ctx)
    pick.to_csv(RES / f"improve_valsel_{proto}{'_final' if final else ''}.csv", index=False)
    print("=== 폴드별 검증 기준 선택 (검증 mae_z) ===")
    print(pick.pivot(index="family", columns="fold", values="selected").to_string())

    # val도 내보낸다 — 결합 가중치 선택(D11)에 제안 모델의 검증 예측이 필요하다
    ev = e[e.split.isin(["val", "cal", "test"])]
    # 계열마다 시드 수가 다를 수 있다 → 이름에 **그 계열의 실제 시드 수**를 박는다.
    # 하나의 k로 뭉뚱그리면 5시드 모델과 10시드 모델이 같은 이름으로 섞여 비교가 흐려진다.
    kf = d.groupby(["family", "condition"]).seed.nunique().groupby("family").min().astype(int)
    print("계열별 앙상블 시드 수:", kf.to_dict())
    a = ev[ev.condition == "A_mse"].copy()
    a["condition"] = "A_mse@ens" + a.family.map(kf).astype(str)
    sel = ev.merge(pick[["family", "fold", "selected"]], on=["family", "fold"])
    b = sel[sel.condition == sel.selected].drop(columns="selected").copy()
    b["condition"] = "valsel@ens" + b.family.map(kf).astype(str)
    out = pd.concat([a, b], ignore_index=True)
    out["seed"] = 0
    out["model"] = out.family + "__" + out.condition
    p = RES / f"preds_improve_{proto}{'_final' if final else ''}.csv"
    out.to_csv(p, index=False)
    print(f"저장 → {p.name} ({len(out)} rows)")
    return out



def compare(proto="P1_realtime", final=False):
    """개선판 제안 모델 대 딥러닝 모델.
    final=False: 1단계 peakaware / valsel@ens3 (D8)
    final=True : 최종 peakaware_drop3 / valsel@ens3 (D9) — 1단계 개선판도 비교 대상에 남긴다."""
    import model_compare as MC
    ctx = E._fold_ctx()
    sfx = "_final" if final else ""
    d = pd.read_csv(RES / f"preds_improve_{proto}{sfx}.csv", parse_dates=["date"])
    fam = FINAL if final else "peakaware"
    tag_ens = sorted({c for c, f in zip(d.condition, d.family)
                      if c.startswith("valsel@") and f == fam})[-1]
    ours = f"{fam} / {tag_ens}"
    M = MC.season_metrics(d, ctx)
    M.to_csv(RES / f"model_compare_{proto}_improve{sfx}_season.csv", index=False)
    rank = M.groupby("model_id").mean(numeric_only=True).sort_values(MC.PRIMARY)
    rank = rank.join(MC.cell_wins(d.assign(model_id=d.family + " / " + d.condition), ctx, ours))
    rank.to_csv(RES / f"model_compare_{proto}_improve{sfx}_rank.csv")
    R = MC.compare(M, ours)
    R.to_csv(RES / f"model_compare_{proto}_improve{sfx}_tests.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("=== 모델별 시즌 평균 (mae_z 오름차순) ===")
    print(rank[["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pte",
                "cell_win_rate"]].round(4).to_string())
    print(f"\n=== 주 종점 mae_z: {ours} − 비교 모델 (음수 = 개선판이 더 정확) ===")
    print(R[R.metric == MC.PRIMARY][["comparator", "delta", "lo", "hi", "p", "p_holm", "p_tost",
                                     "seasons_ours_better"]].sort_values("delta")
          .round(4).to_string(index=False))
    return M, R


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else "P1_realtime"
    final = len(sys.argv) > 2 and sys.argv[2] == "final"
    main(proto, final)
    compare(proto, final)
