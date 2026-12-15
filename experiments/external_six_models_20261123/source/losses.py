"""학습 목적함수 동물원 — "제안 손실이 단순 상향 이동 이상인가"를 가르기 위한 대조군.

리뷰 지적 §1: 제안 손실은 고ILI 과소예측을 직접 벌점화하므로 편향·재현율 개선은
설계상 자명하다. 따라서 **같은 백본·같은 분할·같은 시드**에서 아래를 모두 비교해
"제안 손실만이 주는 것"이 무엇인지(있다면) 분리해야 한다.

  mse            순수 MSE                              — 대조 기준 (조건 A)
  weight_hi      고ILI 표본 가중만 (방향 무관, 대칭)     — '가중' 효과 분리 (조건 B)
  asym_mse       전역 비대칭 MSE (구간 조건 없음)        — '비대칭' 효과 분리
  asym_mae       전역 비대칭 MAE                         — 손실 형태(L1) 민감도
  pinball_q      분위수 회귀 (q=0.5/0.75/0.9)            — 원칙적 상향 예측 대안 (조건 C)
  focal          오차 크기 기반 focal 가중 (감마=λ)      — '어려운 표본 강조' 효과 분리
  proposed       구간 조건부 비대칭 (본 논문 손실)       — 조건 D

사후 보정(additive shift / threshold calibration)은 학습 목적이 아니므로
posthoc.py에서 mse 모델의 예측을 변환해 만든다 (조건 E).

모든 손실은 **스케일된 타깃 공간**에서 계산하며, hi/lo 마스크는 원단위 ILI 기준으로
사전 계산되어 전달된다(train.to_loader). 손실 간 유일한 차이는 목적함수 형태뿐이다.
"""
import torch


def _slope_weight(true, cfg):
    """공통 진폭·상승기 가중 (제안 손실과 동일 전처리). 손실 비교의 공정성을 위해
    모든 후보가 같은 기본 가중을 공유하고, 차이는 구간·방향 항에서만 발생하게 한다."""
    w = 1.0 + cfg.amp_weight * true.abs()
    if true.shape[1] > 1 and cfg.slope_weight > 0:
        s = torch.relu(true[:, 1:] - true[:, :-1])
        s = torch.cat([s[:, :1], s], 1)
        w = w * (1.0 + cfg.slope_weight * s)
    return w


def mse(pred, true, cfg, hi, lo):
    return (_slope_weight(true, cfg) * (pred - true) ** 2).mean()


def weight_hi(pred, true, cfg, hi, lo):
    """고ILI 구간 표본 가중만. 과소/과대 방향을 구분하지 않으므로 '상향 이동' 유인이 없다.
    λ만큼 고ILI 구간의 제곱오차를 키운다."""
    w = _slope_weight(true, cfg) * (1.0 + cfg.peak_area_weight * hi.float())
    return (w * (pred - true) ** 2).mean()


def asym_mse(pred, true, cfg, hi, lo):
    """전역 비대칭 MSE — 구간 조건 없이 과소예측 전체를 λ만큼 더 벌점화."""
    under = (pred < true).float()
    w = _slope_weight(true, cfg) * (1.0 + cfg.peak_area_weight * under)
    return (w * (pred - true) ** 2).mean()


def asym_mae(pred, true, cfg, hi, lo):
    under = (pred < true).float()
    w = _slope_weight(true, cfg) * (1.0 + cfg.peak_area_weight * under)
    return (w * (pred - true).abs()).mean()


def pinball(pred, true, cfg, hi, lo):
    """분위수 회귀. q=cfg.pinball_q. q>0.5면 상향 편향된 예측이 원칙적으로 도출된다.
    'peak 대비'를 원하면 손실을 새로 만들 것 없이 상위 분위수를 예측하면 된다는
    가장 강한 대안 가설이다."""
    q = getattr(cfg, "pinball_q", 0.5)
    e = true - pred
    return (torch.maximum(q * e, (q - 1.0) * e) * _slope_weight(true, cfg)).mean()


def focal(pred, true, cfg, hi, lo):
    """focal-style 가중: 큰 오차일수록 가중 ↑ (방향·구간 무관).
    w = (|e|/(|e|.detach().mean()+eps))^gamma 를 detach해 사용.

    감마는 **λ(peak_area_weight)로 둔다.** 다른 후보 손실에서 λ가 '강도 손잡이'로
    쓰이므로 focal도 같은 손잡이를 갖게 해야 λ 수준 간 비교가 성립한다.
    (λ를 쓰지 않으면 focal_L0.4와 focal_L2가 **완전히 같은 모델**이 되어,
     대조표에 동일한 행이 두 번 실린다.)
    λ=0이면 가중이 사라져 가중 MSE와 같아지므로 그때만 focal_gamma로 되돌린다."""
    g = cfg.peak_area_weight if cfg.peak_area_weight > 0 else getattr(cfg, "focal_gamma", 1.0)
    e = (pred - true).abs()
    scale = (e.detach().mean() + 1e-6)
    w = (e.detach() / scale).clamp(max=10.0) ** g
    return (_slope_weight(true, cfg) * w * (pred - true) ** 2).mean()


def proposed(pred, true, cfg, hi, lo):
    """본 논문 손실: 구간(고/중/저) 조건부 + 방향(과소/과대) 조건부 비대칭."""
    loss = mse(pred, true, cfg, hi, lo)
    if cfg.peak_area_weight > 0:
        hif, lof = hi.float(), lo.float()
        mid = (1.0 - hif) * (1.0 - lof)
        under = (pred < true).float() * hif
        hp = ((true - pred) ** 2 * under).sum() / (under.sum() + 1e-8)
        over = (pred > true).float() * lof
        lp = ((pred - true) ** 2 * over).sum() / (over.sum() + 1e-8)
        mp = ((pred - true) ** 2 * mid).sum() / (mid.sum() + 1e-8)
        loss = loss + cfg.peak_area_weight * (hp + cfg.overestimate_weight * lp + 0.5 * mp)
    if cfg.delta_loss_weight > 0 and true.shape[1] > 1:
        loss = loss + cfg.delta_loss_weight * (
            ((pred[:, 1:] - pred[:, :-1]) - (true[:, 1:] - true[:, :-1])) ** 2).mean()
    return loss


REGISTRY = {
    "mse": mse,
    "weight_hi": weight_hi,
    "asym_mse": asym_mse,
    "asym_mae": asym_mae,
    "pinball": pinball,
    "focal": focal,
    "proposed": proposed,
}


def get(name):
    if name not in REGISTRY:
        raise KeyError(f"unknown loss '{name}' (available: {list(REGISTRY)})")
    return REGISTRY[name]
