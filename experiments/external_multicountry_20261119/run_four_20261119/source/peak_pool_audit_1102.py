"""Diagnose peak-token selection and the causal path in frozen F5 checkpoints.

This is an inference intervention on already trained models, not a retrained
ablation or independent performance test. Run with a Python environment that
has torch, numpy, and pandas installed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import AGE_GROUPS, FoldData, FEATURES
from models import PeakAwarePatchTST, patchify
from protocol import lag_map_of
from splits import make_folds


BASE = Path(__file__).resolve().parent.parent
CKPT = BASE / "checkpoints" / "F5"
RES = BASE / "results"
FOLD = next(f for f in make_folds(nested=True) if f.fold_id == "F5")
FAMILIES = tuple(f"peakaware_cj_A{i}__C_pinball75" for i in range(1, 5))


def token_selection():
    rows = []
    for fold in make_folds(nested=True):
        for age in AGE_GROUPS:
            fd = FoldData(fold, age, seq_len=16, lag_map=lag_map_of("P1b_realtime"))
            origins, _ = fd.test_targets(1)
            if not len(origins):
                continue
            x = fd.window_at(origins)
            delta = x[:, :, FEATURES.index("delta_ili")]
            scores = np.stack([delta[:, i:i + 4].mean(axis=1) for i in range(13)], axis=1)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
            for i in range(len(origins)):
                rows.append(dict(
                    fold=fold.fold_id, age_group=age,
                    top1=int(order[i, 0]), top2=int(order[i, 1]),
                    adjacent=abs(int(order[i, 0]) - int(order[i, 1])) == 1,
                    top1_recent=int(order[i, 0]) >= 9,
                    top1_positive=scores[i, order[i, 0]] > 0,
                    latest_delta_positive=delta[i, -1] > 0,
                ))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "peak_pool_token_selection_1102.csv", index=False)
    print("Token selection:", len(out), "unique one-week-origin windows")
    print(out[["adjacent", "top1_recent", "top1_positive", "latest_delta_positive"]].mean().round(4))
    print("Top-1 patch index distribution:", out.top1.value_counts().sort_index().to_dict())


def frozen_intervention():
    torch.set_num_threads(4)
    paths = sorted(path for family in FAMILIES for path in CKPT.glob(family + "__*__s*.pt"))
    if len(paths) != 20:
        raise ValueError(f"Expected four arms x five frozen seeds; found {len(paths)}")
    kfh = json.loads((RES / "final_1012_k.json").read_text())
    rows = []
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mc, sc = ck["mc"], ck["scaler"]
        assert mc.use_peak_preserving_pool and not mc.use_revin and not mc.use_cross_var_attn
        model = PeakAwarePatchTST(mc)
        model.load_state_dict(ck["state"])
        model.eval()
        seed = int(path.stem.rsplit("__s", 1)[1])
        family = path.stem.split("__C_pinball75", 1)[0]
        for ai, age in enumerate(AGE_GROUPS):
            fd = FoldData(FOLD, age, seq_len=mc.seq_len, max_h=mc.pred_len,
                          features=ck["feats"], lag_map=lag_map_of("P1b_realtime"))
            for horizon in range(1, mc.pred_len + 1):
                origins, targets = fd.test_targets(horizon)
                if not len(origins):
                    continue
                x = fd.window_at(origins)
                age_idx = np.full(len(x), ai, dtype=int)
                xx = patchify(torch.tensor(sc.tx(x, age_idx), dtype=torch.float32),
                              mc.patch_len, mc.stride)
                aa = torch.tensor(age_idx, dtype=torch.long)
                with torch.no_grad():
                    on = model(xx, aa).numpy()
                    saved_weight = model.pool.peak_weight
                    saved_residual = mc.peak_residual_weight
                    model.pool.peak_weight = 0.0
                    mc.peak_residual_weight = 0.0
                    off = model(xx, aa).numpy()
                    model.pool.peak_weight = saved_weight
                    mc.peak_residual_weight = saved_residual
                    model.pool.recent_patches = mc.peak_recent_patches = 6
                    model.pool.min_separation = mc.peak_min_separation = 4
                    recent_diverse = model(xx, aa).numpy()
                    model.pool.recent_patches = mc.peak_recent_patches = 0
                    model.pool.min_separation = mc.peak_min_separation = 0
                cap = 2 * np.nanmax(fd.y_train)
                on = np.clip(sc.inv_y(on, age_idx, x)[:, horizon - 1], 0, cap)
                off = np.clip(sc.inv_y(off, age_idx, x)[:, horizon - 1], 0, cap)
                recent_diverse = np.clip(sc.inv_y(recent_diverse, age_idx, x)[:, horizon - 1], 0, cap)
                rows.extend(dict(
                    family=family, seed=seed, fold="F5", age_group=age, horizon=horizon,
                    target_idx=int(target), y_true=float(y), on=float(p),
                    attention_only=float(q), recent_diverse=float(r),
                    train_sd=float(np.nanstd(fd.y_train) + 1e-8),
                    high_threshold=float(fd.high_threshold),
                ) for target, y, p, q, r in zip(targets, fd.y[targets], on, off, recent_diverse))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "peak_pool_frozen_intervention_1102.csv", index=False)
    keys = ["fold", "age_group", "horizon", "target_idx"]
    ens = out.groupby(keys, as_index=False).agg(
        y_true=("y_true", "first"), on=("on", "mean"),
        attention_only=("attention_only", "mean"), recent_diverse=("recent_diverse", "mean"),
        train_sd=("train_sd", "first"),
        high_threshold=("high_threshold", "first"), n_model=("seed", "size"))
    if not (ens.n_model == 20).all():
        raise ValueError("Some ensemble cells do not contain all 20 networks")
    mult = np.array([kfh[f"F5|{h}"] for h in ens.horizon])
    ens["on"] *= mult
    ens["attention_only"] *= mult
    ens["recent_diverse"] *= mult
    def cell_metrics(g):
        g = g.sort_values("target_idx")
        high = g.y_true >= g.high_threshold
        true_peak = max(float(g.y_true.max()), 1e-8)
        out = {
            "on_smae": np.mean(np.abs(g.on - g.y_true) / g.train_sd),
            "attention_only_smae": np.mean(np.abs(g.attention_only - g.y_true) / g.train_sd),
            "recent_diverse_smae": np.mean(np.abs(g.recent_diverse - g.y_true) / g.train_sd),
            "mean_abs_prediction_shift": np.mean(np.abs(g.on - g.attention_only)),
            "high_smae_on": np.mean(np.abs(g.on[high] - g.y_true[high]) / g.train_sd[high]) if high.any() else np.nan,
            "high_smae_attention_only": np.mean(np.abs(g.attention_only[high] - g.y_true[high]) / g.train_sd[high]) if high.any() else np.nan,
            "high_smae_recent_diverse": np.mean(np.abs(g.recent_diverse[high] - g.y_true[high]) / g.train_sd[high]) if high.any() else np.nan,
            "pae_on": abs(g.on.max() - g.y_true.max()) / true_peak,
            "pae_attention_only": abs(g.attention_only.max() - g.y_true.max()) / true_peak,
            "pae_recent_diverse": abs(g.recent_diverse.max() - g.y_true.max()) / true_peak,
        }
        return pd.Series(out)
    cell = ens.groupby(["age_group", "horizon"]).apply(cell_metrics, include_groups=False).reset_index()
    print("Frozen F5 intervention, final four-variant point ensemble:")
    print("test points", len(ens), "seed rows", len(out))
    print(cell.drop(columns=["age_group", "horizon"]).mean().round(5))
    print("Fraction of changed ensemble forecasts:",
          round(float((np.abs(ens.on - ens.attention_only) > 1e-5).mean()), 4))
    cell.to_csv(RES / "peak_pool_frozen_intervention_cells_1102.csv", index=False)


if __name__ == "__main__":
    token_selection()
    frozen_intervention()
