"""핵심 ablation 재측정 — 5 시드 + 중복 대조군(A0_dup).

배경: 2 시드 실행에서 A0_full과 (구성이 동일한) A10_no_revin이 0.36 MAE 차이를 보였다.
GPU 커널 비결정성이 조기종료 시점 차이로 증폭된 결과로, 다수 ablation Δ가 노이즈에 묻힌다.
→ 시드를 늘리고, **중복 대조군을 명시적으로 포함**해 노이즈 바닥을 함께 보고한다.
"""
import sys, json, os, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES
from run_ablations import ABLATIONS, MODEL_KEYS

FOCUS = {
    "A0_full":          ({}, {}),
    "A0_dup":           ({}, {}),          # 중복 대조군 — 노이즈 바닥 추정
    "A1_no_peak_loss":  ({}, dict(peak_area_weight=0.0)),
    "A4_plain_mse":     ({}, dict(peak_area_weight=0.0, slope_weight=0.0, amp_weight=0.0)),
    "A5_no_peak_pool":  (dict(use_peak_preserving_pool=False), {}),
    "A7_no_peak_resid": (dict(peak_residual_weight=0.0), {}),
    "A14a_no_pretrain": (dict(pretrain=False), {}),
    # --- 2차: 2시드에서 큰 효과를 보인 구조/사전학습 구성 ---
    "A11_no_crossvar":  (dict(use_cross_var_attn=False), {}),
    "A13_no_mixer":     (dict(use_token_mixer=False), {}),
    "A12_single_scale": (dict(use_multiscale_cnn=False), {}),
    "A14b_hk_only":     (dict(pretrain_sources=["hk"]), {}),
    "A14c_us_only":     (dict(pretrain_sources=["us"]), {}),
    "A5c_no_pool_bigD": (dict(use_peak_preserving_pool=False, d_model=96, ff_dim=96), {}),
}


def main(base_cfg, names=None, seeds=(0, 1, 2, 3, 4)):
    names = names or list(FOCUS)
    bm = {k: v for k, v in base_cfg.items() if k in MODEL_KEYS}
    bt = {k: v for k, v in base_cfg.items() if k not in MODEL_KEYS}
    out, t0 = [], time.time()
    for name in names:
        mo, to = FOCUS[name]
        tcfg = TrainConfig(**{**bt, **to})
        # A0_dup은 A0_full과 완전히 같은 설정을 다른 이름으로 재실행
        df = run_config(name, {**bm, **mo}, tcfg=tcfg, seeds=seeds, splits=("test",))
        out.append(df)
        per_seed = df.groupby("seed").apply(
            lambda g: np.abs(g.y_pred - g.y_true).mean(), include_groups=False)
        print(f"  >> {name:18s} MAE={per_seed.mean():7.3f} ± {per_seed.std():5.3f}  "
              f"(시드별: {', '.join(f'{v:.2f}' for v in per_seed)})  {time.time()-t0:.0f}s",
              flush=True)
    d = pd.concat(out, ignore_index=True)
    tag = os.environ.get("CUDA_VISIBLE_DEVICES", "x")
    d.to_csv(RES / f"preds_ablation_focus_{tag}.csv", index=False)
    print(f"저장 → preds_ablation_focus_{tag}.csv")
    return d


if __name__ == "__main__":
    base = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    ns = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    sd = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (0, 1, 2, 3, 4)
    main(base, ns, sd)
