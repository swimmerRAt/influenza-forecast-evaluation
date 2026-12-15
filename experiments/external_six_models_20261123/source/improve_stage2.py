"""2단계 개선 — 학습 분산을 줄이는 설정 탐색 (사전등록 D9).

단계 A  손실 A_mse 고정, 설정 후보 4개(base 제외 3개 학습)를 시드 0·1·2로 학습 → 검증 시즌으로 선별
단계 B  채택된 설정으로 손실 후보 5개 학습 → improve.py의 valsel@ens3 규칙으로 폴드별 선택

출력 파일은 preds_losszoo_{proto}_s2_<설정>.csv 이며 family = "peakaware_<설정>".
peakaware_zoo.py와 같은 형식이라 improve.py·eval_ext.py가 그대로 읽는다.
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES
from loss_zoo import conditions

AMP = (0.75, 1.5)          # D14 진폭 증강 배수
STRESS = (1.3, 1.6)        # D14 진폭 스트레스 검증 배수
VARIANTS = {
    "ema":       (dict(ema_decay=0.99), {}),
    "drop3":     ({}, dict(dropout=0.3)),
    "ema_drop3": (dict(ema_decay=0.99), dict(dropout=0.3)),
    # --- D17 실험 3: 보조 경보 분류 헤드 (가중치 2종 사전 고정) ---
    "alarm03": (dict(alarm_weight=0.3), dict(dropout=0.3, _amp_aug=AMP, alarm_head=True)),
    "alarm10": (dict(alarm_weight=1.0), dict(dropout=0.3, _amp_aug=AMP, alarm_head=True)),
    # --- 구조 기여 분리 ablation (리뷰 지적 5). 최종 설정에서 구성요소를 하나씩 끈다 ---
    "abl_nopool":   ({}, dict(dropout=0.3, _amp_aug=AMP, use_peak_preserving_pool=False)),
    "abl_nocross":  ({}, dict(dropout=0.3, _amp_aug=AMP, use_cross_var_attn=False)),
    "abl_nomulti":  ({}, dict(dropout=0.3, _amp_aug=AMP, use_multiscale_cnn=False)),
    "abl_noanchor": (dict(anchor=False), dict(dropout=0.3, _amp_aug=AMP, force_revin=True)),
    # --- 교수님 지적 3: 지지된 두 요소만 남긴 축소 구조.
    #     구조 제거 실험에서 지지되지 않은 교차변수 어텐션과 다중스케일 임베딩을
    #     **동시에** 빼고, anchored decoding + peak-preserving pooling만 남긴다.
    "abl_coreonly": ({}, dict(dropout=0.3, _amp_aug=AMP,
                              use_cross_var_attn=False, use_multiscale_cnn=False)),
    # --- D14 외삽 개선 후보 (모두 drop3 위에 얹는다) ---
    "d3_base":    ({}, dict(dropout=0.3, _stress_scales=STRESS)),
    "d3_log":     (dict(log_target=True), dict(dropout=0.3, _stress_scales=STRESS)),
    "d3_amp":     ({}, dict(dropout=0.3, _amp_aug=AMP, _stress_scales=STRESS)),
    # --- D22: 기록적 피크 대응 후보 ---
    # 진폭 증강 배수를 넓힌다 — 학습에서 본 적 없는 규모를 더 많이 보여준다
    "d3_amp_wide": ({}, dict(dropout=0.3, _amp_aug=(0.5, 0.75, 1.5, 2.0), _stress_scales=STRESS)),
    # 룩백 26주 (model.py 원래 설정) — 평상 구간의 계절 형태를 더 길게 본다
    "d3_L26":      (dict(seq_len=26), dict(dropout=0.3, _amp_aug=AMP, _stress_scales=STRESS)),
    # D22 규칙 3: 외삽 축 승자(log 배수 앵커) + 평상 축 승자(룩백 26)의 결합
    "d3_log_L26":  (dict(log_target=True, seq_len=26),
                    dict(dropout=0.3, _amp_aug=AMP, _stress_scales=STRESS)),
    "d3_log_amp": (dict(log_target=True), dict(dropout=0.3, _amp_aug=AMP, _stress_scales=STRESS)),
    # --- 한국 패널에서 사전학습의 기여를 직접 잰다 (리뷰 대응).
    #     최종 설정에서 다국가 사전학습만 끈다. 다른 것은 전부 같다.
    "d3_nopre": ({}, dict(dropout=0.3, _amp_aug=AMP, pretrain=False)),
    # --- D25 (2026-09-26 리뷰 대응): 진폭 증강 제거 + 지지되지 않은 구성요소 하나 제거.
    #     어느 쪽을 뺄지는 단계 A 규칙(A_mse, 시드 0·1·2, 검증 mae_z)으로 고른다.
    "d3_nocross": ({}, dict(dropout=0.3, use_cross_var_attn=False)),
    "d3_nomulti": ({}, dict(dropout=0.3, use_multiscale_cnn=False)),
    # Development candidate motivated by the 1102 token audit: top-2 patches
    # are adjacent in 60% of windows, and the best patch is often old.
    "d3_nocross_recentdiverse": ({}, dict(dropout=0.3, use_cross_var_attn=False,
                                          peak_recent_patches=6, peak_min_separation=4)),
    # Let the network suppress the peak-token path when it is unhelpful.
    # This is a new development arm, not part of the frozen 1102 paper model.
    "d3_nocross_adaptive": ({}, dict(dropout=0.3, use_cross_var_attn=False,
                                   peak_recent_patches=6, peak_min_separation=4,
                                   adaptive_peak_pool=True, peak_residual_weight=0.0)),
    "d3_nocross_softpeak": ({}, dict(dropout=0.3, use_cross_var_attn=False,
                                   use_peak_preserving_pool=False,
                                   use_soft_peak_pool=True, peak_recent_patches=6,
                                   peak_residual_weight=0.0)),
    # 1103 development candidate: use lagged observed level/rise/recency for
    # soft token selection and let the observed phase control a bounded gate.
    "d3_nocross_phasepeak": ({}, dict(dropout=0.3, use_cross_var_attn=False,
                                    use_phase_peak_pool=True, peak_recent_patches=6,
                                    peak_residual_weight=0.0)),
    # 두 구성요소를 모두 뺀 판 (증강 없음) — 새 기준에서 '남은 구성요소 제거' ablation 행
    "d3_coreonly": ({}, dict(dropout=0.3, use_cross_var_attn=False, use_multiscale_cnn=False)),
}
# D25 새 제안 구성을 기준으로 한 ablation. 어느 쪽이 채택되든 쓸 수 있게 둘 다 등록한다.
for _w, _k in (("nocross", "use_cross_var_attn"), ("nomulti", "use_multiscale_cnn")):
    _b = dict(dropout=0.3, **{_k: False})
    VARIANTS[f"d3_{_w}_noanchor"] = (dict(anchor=False), {**_b, "force_revin": True})
    # The historical *_nopool arm disabled only the attention/peak mixture.
    # Its peak residual stayed active and increased from 0.03 to 0.10, so it
    # cannot measure the effect of removing the full peak-token pathway.
    VARIANTS[f"d3_{_w}_nopool"] = ({}, {**_b, "use_peak_preserving_pool": False})
    VARIANTS[f"d3_{_w}_nopeak"] = ({}, {**_b, "use_peak_preserving_pool": False,
                                          "peak_residual_weight": 0.0})
    if _w == "nocross":
        # A/B/C/D factorial comparison: nopeak, pool only, residual only,
        # and the original combined path. Hold residual at its original 0.03.
        VARIANTS["d3_nocross_poolonly"] = ({}, {**_b, "peak_residual_weight": 0.0})
        VARIANTS["d3_nocross_residualonly"] = ({}, {**_b,
                                                  "use_peak_preserving_pool": False,
                                                  "peak_residual_weight": 0.03})
    VARIANTS[f"d3_{_w}_nopre"] = ({}, {**_b, "pretrain": False})
# 1012 폴드별 전면 선택 후보 (docs/protocol_1011_perfold_full.md): dropout × lookback × 구조
for _d in (2, 3):
    for _w, _k in (("nocross", "use_cross_var_attn"), ("nomulti", "use_multiscale_cnn")):
        VARIANTS.setdefault(f"d{_d}_{_w}", ({}, {"dropout": _d / 10, _k: False}))
        VARIANTS[f"d{_d}_{_w}_L26"] = (dict(seq_len=26), {"dropout": _d / 10, _k: False})
# 1012-개선 큰 코퍼스·공동 학습 팔 (docs/protocol_1012_corpus_joint.md) — 모두 그림 1 구성
_fig1 = {"dropout": 0.3, "use_cross_var_attn": False}
VARIANTS["cj_A1"] = ({}, {**_fig1, "pretrain_sources": ["big"]})
VARIANTS["cj_A2"] = ({}, {**_fig1, "pretrain_sources": ["bignh"]})
VARIANTS["cj_A3"] = ({}, {**_fig1, "pretrain_sources": ["big"], "_joint_src": "big", "_joint_ratio": 1.0})
VARIANTS["cj_A4"] = ({}, {**_fig1, "pretrain_sources": ["bignh"], "_joint_src": "bignh", "_joint_ratio": 1.0})
# Matched full-pathway ablations for the final four-variant ensemble. Each arm
# keeps its original data, joint-fine-tuning rule, objective, and seeds.
for _arm in ("cj_A1", "cj_A2", "cj_A3", "cj_A4"):
    _train_extra, _arch_extra = VARIANTS[_arm]
    VARIANTS[f"{_arm}_nopeak"] = (
        dict(_train_extra),
        {**_arch_extra, "use_peak_preserving_pool": False, "peak_residual_weight": 0.0},
    )
    VARIANTS[f"{_arm}_recentdiverse"] = (
        dict(_train_extra),
        {**_arch_extra, "peak_recent_patches": 6, "peak_min_separation": 4},
    )
LOSSES_B = ["A_mse", "asym_mae_L2", "C_pinball75", "weight_hi_L0.4", "asym_mae_L0.4"]


def run(variant, conds, proto="P1_realtime", seeds=(0, 1, 2), tag=""):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[variant]
    ablation = {"pretrain_sources": best["pretrain_sources"], **ab_extra}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    fam = f"peakaware_{variant}"
    # tag: 여러 프로세스가 같은 설정을 나눠 돌릴 때 출력 파일을 분리한다 (동시 쓰기 방지)
    out_p = RES / f"preds_losszoo_{proto}_s2_{variant}{tag}.csv"
    done = pd.read_csv(out_p) if out_p.exists() else pd.DataFrame()
    have = set(done.condition.unique()) if len(done) else set()
    parts = [done] if len(done) else []
    cmap = dict(conditions())
    t0 = time.time()
    for c in conds:
        if c in have:
            continue
        ckw = cmap[c]
        # t_extra가 BEST_CONFIG 키를 덮어쓸 수 있으므로 먼저 병합한다(중복 인자 오류 방지)
        merged = {**tkw, **t_extra, "protocol": proto, "nested_folds": True, **ckw}
        tcfg = TrainConfig(**merged)
        df = run_config(f"{fam}__{c}", ablation, tcfg=tcfg, seeds=seeds,
                        splits=("val", "cal", "test"))
        df["family"] = fam; df["condition"] = c; df["loss"] = ckw["loss_name"]
        df["lam"] = ckw.get("peak_area_weight", 0.0); df["q"] = ckw.get("pinball_q", np.nan)
        df["protocol"] = proto
        parts.append(df)
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        v = df[df.split == "val"]
        print(f"  >> {fam} {c:16s} valMAE={np.abs(v.y_pred - v.y_true).mean():.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    variant = sys.argv[1]
    conds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A_mse"]
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    run(variant, conds, tag=tag)
