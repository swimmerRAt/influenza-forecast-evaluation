"""PP-Former + Ridge-AT 앙상블 (docs/protocol_1010_finetune_ensemble.md §B, 2026-10-10).

예측 = w·PP-Former(pp_strict_S1) + (1−w)·Ridge-AT@strict. w 는 폴드마다 자기 tuning 시즌 검증 sMAE 로 고른다.
검증 창 Ridge 예측은 학습 시즌만으로 적합(pp_linanchor.RidgeBase). 테스트는 w 확정 뒤 한 번.

  python3 ens_ridge.py select   # w 선택 (검증만)
  python3 ens_ridge.py test     # 확정 w 로 테스트 지표 한 번
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import RES
import eval_1006 as V
import protocol as P
from dataset import FoldData, AGE_GROUPS
from splits import make_folds
from pp_linanchor import RidgeBase, ALPHA

KEYS = ["fold", "age_group", "horizon", "target_idx"]
GRID = np.round(np.arange(0, 1.01, 0.1), 1)
ENS = "pp_ridge_ens / strict"


def ridge_val():
    lm = P.lag_map_of("P1b_realtime")
    rows = []
    for f in make_folds(nested=True):
        for a in AGE_GROUPS:
            fd = FoldData(f, a, seq_len=16, lag_map=lm)
            rb = RidgeBase(fd, ALPHA[f.fold_id])
            for h in range(1, 5):
                t, tau = fd.test_targets(h, "val")
                if not len(t):
                    continue
                b = np.clip(rb.at(fd.window_at(t), "val")[:, h - 1], 0, None)
                rows += [dict(fold=f.fold_id, age_group=a, horizon=h, target_idx=int(k), y_ridge=float(v))
                         for k, v in zip(tau, b)]
    return pd.DataFrame(rows)


def select():
    d, ctx, keep, s1 = V.build_common()
    pp = d[(d.model_id == V.PP_S1) & (d.split == "val")][KEYS + ["y_true", "y_pred"]]
    m = pp.merge(ridge_val(), on=KEYS, how="inner")
    assert len(m) == len(pp), (len(m), len(pp))
    m["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(m.fold, m.age_group)]
    out, scores = {}, {}
    for f, g in m.groupby("fold"):
        s = {float(w): float((np.abs(w * g.y_pred + (1 - w) * g.y_ridge - g.y_true) / g.sd).mean()) for w in GRID}
        best = min(s.values())
        out[f] = max(w for w, v in s.items() if v <= best + 1e-12)
        scores[f] = {k: round(v, 4) for k, v in s.items()}
    rep = dict(w=out, val_scores=scores, n_val=int(len(m)))
    print(json.dumps(rep, indent=1))
    (RES / "ens_ridge_select.json").write_text(json.dumps(rep, indent=1))
    return rep


def test():
    from scipy import stats
    import model_compare as MC
    W = json.loads((RES / "ens_ridge_select.json").read_text())["w"]
    d, ctx, keep, s1 = V.build_common()
    pp = d[(d.model_id == V.PP_S1) & d.split.isin(["cal", "test"])].copy()
    rt = d[(d.model_id == V.RID_S) & d.split.isin(["cal", "test"])][KEYS + ["split", "y_pred"]]
    e = pp.merge(rt.rename(columns={"y_pred": "y_r"}), on=KEYS + ["split"], how="inner")
    assert len(e) == len(pp), (len(e), len(pp))
    w = e.fold.map(W).astype(float)
    e["y_pred"] = w * e.y_pred + (1 - w) * e.y_r
    e = e.drop(columns="y_r")
    e["model_id"] = ENS
    e["family"], e["condition"] = "pp_ridge_ens", "strict"
    ids = [ENS, V.PP_S1, V.RID_S, V.GBM_S]
    x = pd.concat([d[d.model_id.isin(ids[1:])], e], ignore_index=True)
    M = MC.season_metrics(x, ctx)
    T = M.groupby("model_id")[["mae_z", "mae", "rec_mfar", "auc_cell"]].mean().loc[ids]
    tests = [V.paired(M, ENS, b, "mae_z") for b in ids[1:]]
    rep = dict(w=W, table=T.round(4).to_dict(orient="index"),
               tests=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in tests],
               per_season=M[M.model_id.isin(ids)].pivot(index="model_id", columns="fold", values="mae_z").round(4).to_dict(orient="index"))
    print(T.round(4).to_string()); print(json.dumps(rep["tests"], indent=1)); print(rep["per_season"])
    (RES / "ens_ridge_test.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]]()
