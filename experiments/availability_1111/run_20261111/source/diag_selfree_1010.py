"""H2(고르지 말고 평균) 효과 가늠 (2026-10-10, docs/plan_1010_superiority.md) — 튜닝(val)·보정(cal) 시즌만 사용. 테스트는 읽지 않는다.

후보 10개(구조 2 × 손실 5) × 시드 5. 폴드별로
  - 후보별 5시드 평균 앙상블 점수
  - 튜닝 시즌 최저 후보(선택) / 후보 중앙값 / 50개 전체 평균 / 50개 전체 중앙값(시드·후보)
  - 시드 결합 평균 vs 중앙값
보정 시즌은 선택·조기종료에 쓰이지 않으므로 '선택 vs 평균'을 표본 밖에서 비교할 수 있다.
"""
import sys, json
from pathlib import Path
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import numpy as np, pandas as pd
import eval_ext as E
from train import RES

files = [f"preds_losszoo_P1b_realtime_s2_d3_{a}{s}.csv" for a in ("nocross", "nomulti")
         for s in ("", "_b", "_s34a", "_s34b")]
LOSSES = ["A_mse", "C_pinball75", "asym_mae_L0.4", "asym_mae_L2", "weight_hi_L0.4"]
cols = ["family", "condition", "seed", "fold", "age_group", "horizon", "target_idx", "split", "y_true", "y_pred"]
d = pd.concat([pd.read_csv(RES / f, usecols=cols) for f in files], ignore_index=True)
d = d[d.split.isin(["val", "cal"]) & d.condition.isin(LOSSES)]
ctx = E._fold_ctx()
d["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(d.fold, d.age_group)]
d["cand"] = d.family.str.replace("peakaware_", "") + "/" + d.condition
KEY = ["fold", "age_group", "horizon", "target_idx"]

# 시드 수 확인
print(d.groupby(["cand"]).seed.nunique().to_string())

out = {}
for split in ("val", "cal"):
    s = d[d.split == split]
    W = s.pivot_table(index=KEY + ["y_true", "sd"], columns=["cand", "seed"], values="y_pred")
    W = W.dropna()
    y = W.index.get_level_values("y_true").to_numpy(); sd = W.index.get_level_values("sd").to_numpy()
    fold = W.index.get_level_values("fold").to_numpy()
    res = {}
    for f in ["F2", "F3", "F4", "F5"]:
        m = fold == f
        sc = lambda p: float(np.mean(np.abs(p[m] - y[m]) / sd[m]))
        cands = sorted(set(c for c, _ in W.columns))
        mean_ens = {c: W[c].mean(1).to_numpy() for c in cands}
        med_ens = {c: W[c].median(1).to_numpy() for c in cands}
        single = {c: [sc(W[c][k].to_numpy()) for k in W[c].columns] for c in cands}
        cs = {c: sc(mean_ens[c]) for c in cands}
        res[f] = dict(
            n=int(m.sum()),
            single_seed_mean=float(np.mean([np.mean(v) for v in single.values()])),
            cand_ens_median=float(np.median(list(cs.values()))),
            cand_ens_min=float(min(cs.values())),
            cand_ens_max=float(max(cs.values())),
            all50_mean=sc(W.mean(1).to_numpy()),
            all50_median=sc(W.median(1).to_numpy()),
            cand_medseed_median=float(np.median([sc(med_ens[c]) for c in cands])),
            per_cand={c: round(v, 4) for c, v in cs.items()},
        )
    out[split] = res

# 보정 시즌에서: 튜닝 시즌으로 고른 후보(전체 10개 중 최저, 그리고 S1 방식: A_mse 로 구조 → 손실)의 성적
sel = {}
for f in ["F2", "F3", "F4", "F5"]:
    v = out["val"][f]["per_cand"]; c_ = out["cal"][f]["per_cand"]
    best_any = min(v, key=v.get)
    arch = min(["d3_nocross/A_mse", "d3_nomulti/A_mse"], key=lambda k: v[k]).split("/")[0]
    best_s1 = min([k for k in v if k.startswith(arch + "/")], key=v.get)
    sel[f] = dict(val_best_any=best_any, cal_of_val_best_any=c_[best_any],
                  val_s1=best_s1, cal_of_val_s1=c_[best_s1],
                  cal_median=out["cal"][f]["cand_ens_median"], cal_all50=out["cal"][f]["all50_mean"],
                  cal_all50_median=out["cal"][f]["all50_median"], cal_best=out["cal"][f]["cand_ens_min"])
out["selection_on_cal"] = sel

for split in ("val", "cal"):
    T = pd.DataFrame(out[split]).T.drop(columns="per_cand")
    print(f"\n=== {split} ==="); print(T.round(4).to_string()); print("mean", T.drop(columns="n").astype(float).mean().round(4).to_dict())
S = pd.DataFrame(sel).T
print("\n=== 튜닝 시즌 선택 → 보정 시즌 성적 ==="); print(S.to_string())
num = S[["cal_of_val_best_any", "cal_of_val_s1", "cal_median", "cal_all50", "cal_all50_median", "cal_best"]].astype(float)
print("mean", num.mean().round(4).to_dict())
(Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "diag1010_selfree.json").write_text(json.dumps(out, indent=1))
