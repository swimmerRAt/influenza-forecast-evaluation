"""'수준 = 정점' 습관 끊기 실험 집계 (docs/protocol_1010_scalefree.md). 검증 시즌만 본다.

stage_a : 설계별 단계 A 점수·채택 판정 + 습관 측정(H1 상승·고수준 하락예측 비율, H2 진폭 응답)
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
import protocol as P
from train import RES
from dataset import FoldData, AGE_GROUPS
from splits import make_folds

PROTO = "P1b_realtime"
FOLDS = ["F2", "F3", "F4", "F5"]
ARCHS = ["d3_nocross", "d3_nomulti"]
DESIGNS = ["base", "amp", "amp_pre", "rel"]
KEYS = ["fold", "age_group", "horizon", "target_idx", "split"]


def load(design, arch):
    fs = sorted(RES.glob(f"preds_scalefree_{PROTO}_{design}_{arch}_A_s*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(KEYS + ["condition", "seed"])


def ens(d, seeds=(0, 1, 2)):
    d = d[d.seed.isin(seeds)]
    g = d.groupby(KEYS + ["condition"]).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                           k=("seed", "nunique")).reset_index()
    return g[g.k == len(seeds)].drop(columns="k")


def context():
    """(fold, age) → 학습 최대·q90, (fold, age, h, target_idx) → 원점의 마지막 발표값."""
    lm = P.lag_map_of(PROTO)
    info, last = {}, {}
    for f in make_folds(nested=True):
        for a in AGE_GROUPS:
            fd = FoldData(f, a, seq_len=16, lag_map=lm)
            info[(f.fold_id, a)] = dict(mx=float(np.nanmax(fd.y_train)), q90=float(np.nanquantile(fd.y_train, 0.9)))
            ii = fd.features.index("ili")
            for h in range(1, 5):
                t, tau = fd.test_targets(h, "val")
                if len(t):
                    for x, k in zip(fd.window_at(t)[:, -1, ii], tau):
                        last[(f.fold_id, a, h, int(k))] = float(x)
    return info, last


def habits(e, info, last):
    """폴드별 H1(75%·50%)·H2(×1.3, ×1.6). e = 앙상블 예측(val, valx1.3, valx1.6)."""
    e = e.copy()
    e["s"] = e.split.map({"val": 1.0, "valx1.3": 1.3, "valx1.6": 1.6})
    e = e[e.s.notna()]
    e["last"] = [last[(f, a, int(h), int(t))] * s for f, a, h, t, s in
                 zip(e.fold, e.age_group, e.horizon, e.target_idx, e.s)]
    e["lvl"] = e["last"] / [info[(f, a)]["mx"] for f, a in zip(e.fold, e.age_group)]
    rise = e.y_true > e["last"]
    out = {}
    for f in FOLDS:
        m = (e.fold == f) & rise
        r = {}
        for th in (0.75, 0.5):
            mm = m & (e.lvl >= th)
            r[f"H1@{int(th * 100)}"] = round(float((e.y_pred[mm] < e["last"][mm]).mean()), 3) if mm.sum() else None
            r[f"n@{int(th * 100)}"] = int(mm.sum())
        b = e[(e.fold == f) & (e.split == "val")].set_index(["age_group", "horizon", "target_idx"])
        hi = b.y_true >= [info[(f, a)]["q90"] for a in b.index.get_level_values(0)]
        for s in (1.3, 1.6):
            x = e[(e.fold == f) & (e.split == f"valx{s:g}")].set_index(["age_group", "horizon", "target_idx"])
            idx = b.index[hi.values].intersection(x.index)
            r[f"H2x{s:g}"] = round(float(x.loc[idx, "y_pred"].mean() / b.loc[idx, "y_pred"].mean()), 3) if len(idx) else None
        r["n_hi"] = int(hi.sum())
        out[f] = r
    return out


def stage_a():
    ctx = E._fold_ctx()
    info, last = context()
    old = json.loads((RES / "strict_report.json").read_text())["stageA_d3"]["scores"]
    old_best = pd.Series({f: min(old[f][f"peakaware_{v}"] for v in ARCHS) for f in FOLDS})
    rep, table, hab = {}, {}, {}
    for dsg in DESIGNS:
        sc, E_ = {}, {}
        for v in ARCHS:
            try:
                e = ens(load(dsg, v))
            except ValueError:
                continue
            E_[v] = e
            x = e[e.split == "val"].copy()
            x["z"] = (x.y_pred - x.y_true).abs() / [ctx[(f, a)]["sd"] for f, a in zip(x.fold, x.age_group)]
            sc[v] = x.groupby("fold").z.mean().reindex(FOLDS)
            table[f"{dsg}_{v}"] = sc[v]
        if len(sc) < 2:
            continue
        S = pd.DataFrame(sc)
        win = S.idxmin(1); best = S.min(1)
        better = int((best < old_best).sum())
        rep[dsg] = dict(arch_winner=win.to_dict(), best=best.round(4).to_dict(), mean=round(float(best.mean()), 4),
                        folds_better=better, candidate=(better >= 3) and dsg != "base")
        we = pd.concat([E_[win[f]][E_[win[f]].fold == f] for f in FOLDS])
        hab[dsg] = habits(we, info, last)
    T = pd.DataFrame(table).T[FOLDS]
    T.loc["기존 단계A 승자(기록)"] = old_best
    pd.set_option("display.width", 220)
    print(T.round(4).to_string())
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    print(pd.DataFrame({(d, f): v for d, x in hab.items() for f, v in x.items()}).T.to_string())
    (RES / "scalefree_stageA.json").write_text(json.dumps(dict(scores=T.round(5).to_dict(), judge=rep,
                                                               habits=hab, old_best=old_best.to_dict()),
                                                          indent=1, ensure_ascii=False))
    return rep, hab


if __name__ == "__main__":
    stage_a()
