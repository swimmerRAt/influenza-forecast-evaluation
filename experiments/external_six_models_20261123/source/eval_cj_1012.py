"""큰 코퍼스·공동 학습 팔 판정 (docs/protocol_1012_corpus_joint.md §3–4). 결과 계산 전 작성."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, eval_ext as E, eval_1006 as V
from train import RES
pd.set_option("display.width", 220)
ARMS = {"A0": "peakaware_d3_nocross", "A1": "peakaware_cj_A1", "A2": "peakaware_cj_A2", "A3": "peakaware_cj_A3", "A4": "peakaware_cj_A4"}
K = ["fold", "age_group", "horizon", "date"]


def ens(dl, split):
    x = dl[dl.family.isin(ARMS.values()) & (dl.condition == "A_mse") & (dl.split == split)]
    e = R._ensemble(x)
    assert e.groupby("family").seed.max().min() >= 0 if "seed" in e else True
    return e


def main():
    ctx = E._fold_ctx()
    dl = R._load_dl("P1b_realtime")
    nseed = dl[dl.family.isin(ARMS.values()) & (dl.condition == "A_mse")].groupby("family").seed.nunique()
    print("seeds per arm", nseed.to_dict()); assert (nseed == 5).all()
    out = {}
    for split in ("val", "test"):
        e = ens(dl, split)
        cnt = e.groupby(K).family.nunique(); keep = cnt[cnt == len(ARMS)].index
        e = e.set_index(K).loc[keep].reset_index(); e["z"] = R._aez(e, ctx)
        hi = np.array([ctx[(f, a)]["high"] for f, a in zip(e.fold, e.age_group)])
        e["peak"] = e.y_true.values >= hi
        t = e.groupby(["family", "fold"]).z.mean().unstack(); t["mean"] = t.mean(1)
        pk = e[e.peak].groupby("family").z.mean()
        bias = ((e.y_pred - e.y_true) / [ctx[(f, a)]["sd"] for f, a in zip(e.fold, e.age_group)])[e.peak].groupby(e.family[e.peak]).mean()
        t["peak_sMAE"] = pk; t["peak_bias"] = bias
        t.index = [k for f in t.index for k, v in ARMS.items() if v == f]
        out[split] = t.round(4)
        print(f"\n== {split} (공유점 {len(keep)})"); print(t.round(3).to_string())
    v = out["val"]["mean"]; best = v.idxmin()
    verdict = best if v[best] <= v["A0"] - 0.005 else "A0 (개선 없음)"
    rep = {"val_mean": v.to_dict(), "selected": verdict, "test_mean": out["test"]["mean"].to_dict()}
    (RES / "cj_1012_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print("\n선택(튜닝 규칙):", verdict)


if __name__ == "__main__":
    main()
