"""학습 길이 진단 (2026-10-10): 현행 구성(d3_nocross, A_mse)이 각 단계에서 몇 epoch 돌고 어디서 최적이었나.
train.run_epochs 와 같은 루프에 epoch 기록만 더한 판으로 바꿔 끼운다. 예측·선택에는 쓰지 않는다.
"""
import sys, json, math
from pathlib import Path
import numpy as np, torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
import train as T
from train import TrainConfig, RES, DEVICE, compute_loss
from models import patchify
from splits import make_folds
from improve_stage2 import VARIANTS
from loss_zoo import conditions

LOG = []


def run_epochs_logged(model, dl_tr, dl_va, cfg, tcfg, epochs, lr, patience, param_groups=None, verbose=False):
    opt = torch.optim.AdamW(param_groups or model.parameters(), lr=lr, weight_decay=tcfg.weight_decay)
    best, best_state, bad, best_ep, ep = np.inf, None, 0, -1, -1
    for ep in range(epochs):
        f = min(1.0, (ep + 1) / max(1, tcfg.warmup))
        cur = lr * f * (0.5 * (1 + math.cos(math.pi * min(1.0, ep / epochs))) if ep >= tcfg.warmup else 1.0)
        for g in opt.param_groups:
            g["lr"] = cur * g.get("lr_mult", 1.0)
        model.train()
        for Xb, Yb, Ab, Hb, Lb in dl_tr:
            Xb, Yb, Ab, Hb, Lb = Xb.to(DEVICE), Yb.to(DEVICE), Ab.to(DEVICE), Hb.to(DEVICE), Lb.to(DEVICE)
            opt.zero_grad()
            p = model(patchify(Xb, cfg.patch_len, cfg.stride),
                      Ab if getattr(model, "age_emb", None) is not None else None)
            loss = compute_loss(p, Yb, tcfg, Hb, Lb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval(); vs, vn = 0.0, 0
        with torch.no_grad():
            for Xb, Yb, Ab, _, _ in dl_va:
                Xb, Yb, Ab = Xb.to(DEVICE), Yb.to(DEVICE), Ab.to(DEVICE)
                p = model(patchify(Xb, cfg.patch_len, cfg.stride),
                          Ab if getattr(model, "age_emb", None) is not None else None)
                vs += float(torch.abs(p - Yb).mean()) * len(Xb); vn += len(Xb)
        v = vs / max(vn, 1)
        if v < best - 1e-5:
            best, best_state, bad, best_ep = v, {k: t.detach().clone() for k, t in model.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    LOG.append(dict(max_epochs=epochs, patience=patience, ran=ep + 1, best_epoch=best_ep + 1,
                    hit_cap=(ep + 1 == epochs and bad < patience)))
    return best


T.run_epochs = run_epochs_logged


def main(folds, seed=0, variant="d3_nocross"):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[variant]
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra, "_name": variant}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    tcfg = TrainConfig(**{**tkw, **t_extra, "protocol": "P1b_realtime", "nested_folds": True,
                          **dict(conditions())["A_mse"]})
    out = {}
    for f in make_folds(nested=True):
        if f.fold_id not in folds:
            continue
        LOG.clear()
        T._run_fold_impl(f, tcfg, ablation, seed, splits=())
        names = ["사전학습", "동결 단계", "미세조정"]
        out[f.fold_id] = {n: r for n, r in zip(names, LOG)}
        print(f.fold_id, json.dumps(out[f.fold_id], ensure_ascii=False), flush=True)
    (RES / "diag1010_epochs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1].split(","), seed=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
