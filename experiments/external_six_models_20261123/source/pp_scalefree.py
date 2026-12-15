"""'수준 = 정점' 습관 끊기 (2026-10-10, docs/protocol_1010_scalefree.md).

설계
  base    : 기존 PP-Former 그대로 + 스트레스 출력(검증 ×1.3·×1.6). 습관 측정 기준선 전용(판정에 쓰지 않음).
  amp     : 한국 학습 창 진폭 증강 0.75·1.5배 (D14 _amp_aug 재사용)
  amp_pre : amp + 사전학습 코퍼스에도 같은 배율 복사본
  rel     : 규모 무관 입력 — ILI 계열 log1p 에서 창의 마지막 발표값 log1p 를 뺀다 + log1p 성장률 타깃

train._run_fold_impl 이 모듈 전역 이름 Scaler·_pw 를 쓰므로 프로세스 안에서 그 둘만 바꿔 끼운다.
출력 results/preds_scalefree_{proto}_{design}_{arch}{tag}.csv (preds_losszoo_* 와 이름을 달리함)
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train as T
from train import TrainConfig, run_config, RES
from loss_zoo import conditions
from improve_stage2 import VARIANTS, AMP, STRESS

ILI_AMP = ("ili", "ili_lag1", "ili_lag2", "ili_lag3", "delta_ili")


class RelScaler(T.Scaler):
    """log1p + anchored 성장률 타깃, 입력 ILI 계열은 마지막 발표값 대비 log 배율."""

    def __init__(self, X, y, A, n_ages, log_target=True, anchor=True, feats=None):
        super().__init__(X, y, A, n_ages, True, True, feats)
        Xr = self._rel(self._pre(X.copy()))
        for a in range(n_ages):
            m = A == a
            if m.sum() == 0:
                continue
            self.x_mu[a] = np.nanmean(Xr[m], (0, 1)); self.x_sd[a] = np.nanstd(Xr[m], (0, 1)) + 1e-8

    def _rel(self, Xl):
        Xl[..., self.ili_all] = Xl[..., self.ili_all] - Xl[:, -1, self.ili_i][:, None, None]
        return Xl

    def tx(self, X, A):
        Xr = self._rel(self._pre(X.copy()))
        return (Xr - self.x_mu[A][:, None, :]) / self.x_sd[A][:, None, :]


_orig_pw = T._pw


def _pw_amp(d, cfg, feats=None):
    """사전학습 창에 진폭 배율 복사본을 붙인다 (폴드 분위 사상 뒤)."""
    out = _orig_pw(d, cfg, feats)
    if out is None:
        return None
    X, Y = out
    feats = feats or T.FEATURES
    ic = [feats.index(c) for c in ILI_AMP if c in feats]
    Xs, Ys = [X], [Y]
    for s in AMP:
        Xa = X.copy(); Xa[..., ic] *= s
        Xs.append(Xa); Ys.append(Y * s)
    return np.concatenate(Xs), np.concatenate(Ys)


def setup(design, arch):
    t_extra, ab_extra = VARIANTS[arch]
    t_extra, ab_extra = dict(t_extra), {**ab_extra, "_stress_scales": STRESS}
    if design in ("amp", "amp_pre"):
        ab_extra["_amp_aug"] = AMP
    if design == "amp_pre":
        T._pw = _pw_amp
    if design == "rel":
        t_extra["log_target"] = True
        T.Scaler = RelScaler
    # docs/protocol_1010_finetune_ensemble.md §A: 미세조정 백본 학습률 배수만 바꾼다
    if design == "headonly":
        t_extra["backbone_lr_mult"] = 0.0
    if design == "bb001":
        t_extra["backbone_lr_mult"] = 0.01
    return t_extra, ab_extra


def run(design, arch, conds, proto="P1b_realtime", seeds=(0,), tag=""):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = setup(design, arch)
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    out_p = RES / f"preds_scalefree_{proto}_{design}_{arch}{tag}.csv"
    parts, cmap, t0 = [], dict(conditions()), time.time()
    fam = f"psf_{design}_{arch}"
    for c in conds:
        tcfg = TrainConfig(**{**tkw, **t_extra, "protocol": proto, "nested_folds": True, **cmap[c]})
        df = run_config(f"{fam}__{c}", ablation, tcfg=tcfg, seeds=seeds, splits=("val", "cal", "test"))
        df["family"] = fam; df["condition"] = c; df["protocol"] = proto
        parts.append(df)
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        v = df[df.split == "val"]
        print(f"  >> {fam} {c} seeds={seeds} valMAE={np.abs(v.y_pred - v.y_true).mean():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3].split(","),
        seeds=tuple(int(s) for s in sys.argv[4].split(",")), tag=sys.argv[5] if len(sys.argv) > 5 else "")
