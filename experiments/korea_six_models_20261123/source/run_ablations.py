"""Ablation 실행 (설계서 §6, Table 4). 모델 플래그 + 학습 설정 + 피처셋 모두 커버."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from dataset import FEATURES
from train import TrainConfig, run_config, RES

NO_LAG   = [c for c in FEATURES if "_lag" not in c]
UNIVAR   = ["ili", "delta_ili", "ili_lag1", "ili_lag2", "ili_lag3"]
NO_PEAKF = [c for c in FEATURES if c != "days_since_peak"]

# (이름, 모델/학습 오버라이드, 학습설정 오버라이드)
ABLATIONS = {
    "A0_full":            ({}, {}),
    # --- peak-aware 손실 ---
    "A1_no_peak_loss":    ({}, dict(peak_area_weight=0.0)),
    "A2_no_overest":      ({}, dict(overestimate_weight=0.0)),
    "A3_no_slope":        ({}, dict(slope_weight=0.0)),
    "A4_plain_mse":       ({}, dict(peak_area_weight=0.0, slope_weight=0.0, amp_weight=0.0)),
    # --- peak-aware 구조 ---
    "A5_no_peak_pool":    (dict(use_peak_preserving_pool=False), {}),
    "A6_peak_attn_pool":  (dict(use_peak_preserving_pool=False, use_peak_aware_attention=True), {}),
    "A7_no_peak_resid":   (dict(peak_residual_weight=0.0), {}),
    "A8_no_dsp_feat":     (dict(_features=NO_PEAKF), {}),
    # --- 일반 구성요소 ---
    "A10_no_revin":       (dict(use_revin=False), {}),
    "A11_no_crossvar":    (dict(use_cross_var_attn=False), {}),
    "A12_single_scale":   (dict(use_multiscale_cnn=False), {}),
    "A13_no_mixer":       (dict(use_token_mixer=False), {}),
    "A14a_no_pretrain":   (dict(pretrain=False), {}),
    "A14b_hk_only":       (dict(pretrain_sources=["hk"]), {}),
    "A14c_us_only":       (dict(pretrain_sources=["us"]), {}),
    "A15_no_lag":         (dict(_features=NO_LAG), {}),
    "A16_univariate":     (dict(_features=UNIVAR), {}),
    "A17_no_staged_ft":   ({}, dict(freeze_epochs=0)),
    "A18_no_phase_inj":   (dict(use_phase_injection=False), {}),
    # --- 파라미터 수 통제군 (§6.1) ---
    "A5c_no_pool_bigD":   (dict(use_peak_preserving_pool=False, d_model=96, ff_dim=96), {}),
    "A12c_single_bigD":   (dict(use_multiscale_cnn=False, d_model=96, ff_dim=96), {}),
}


MODEL_KEYS = {"pretrain_sources", "d_model", "ff_dim", "n_layers", "head_hidden",
              "use_revin", "use_cross_var_attn", "pretrain"}

def main(base_cfg: dict, names=None, seeds=(0, 1, 2)):
    names = names or list(ABLATIONS)
    base_model = {k: v for k, v in base_cfg.items() if k in MODEL_KEYS}
    base_train = {k: v for k, v in base_cfg.items() if k not in MODEL_KEYS}
    out, t0 = [], time.time()
    for name in names:
        mo, to = ABLATIONS[name]
        tcfg = TrainConfig(**{**base_train, **to})
        df = run_config(name, {**base_model, **mo}, tcfg=tcfg, seeds=seeds, splits=("test",))
        out.append(df)
        ae = np.abs(df.y_pred - df.y_true).mean()
        print(f"  >> {name:20s} TEST MAE={ae:7.3f}   ({time.time()-t0:.0f}s)", flush=True)
    d = pd.concat(out, ignore_index=True)
    import os
    suffix = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    out = RES / f"preds_ablations_{suffix}.csv"
    d.to_csv(out, index=False)
    print(f"저장 → {out.name} ({len(d)} rows)")
    return d


if __name__ == "__main__":
    import json
    base = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    ns = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    sd = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (0, 1, 2)
    main(base, ns, sd)
