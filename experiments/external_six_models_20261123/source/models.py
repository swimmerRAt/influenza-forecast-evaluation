"""Peak-Aware PatchTST — 주간 단위 이식본 (설계서 §6 ablation 플래그 전부 노출).

원본 model.py의 아키텍처를 보존하되:
  - 전역변수 의존 제거 → ModelConfig
  - 배치 파이썬 루프 벡터화 (peak feature gather)
  - 연령군 임베딩 추가 (pooled 학습 지원)
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    in_features: int = 14
    seq_len: int = 16
    patch_len: int = 4
    stride: int = 1
    pred_len: int = 4
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    ff_dim: int = 64
    dropout: float = 0.2
    head_hidden: List[int] = field(default_factory=lambda: [64, 32])
    # --- peak-aware 구성요소 (ablation) ---
    use_peak_preserving_pool: bool = True
    use_peak_aware_attention: bool = False
    peak_pool_weight: float = 0.1
    peak_residual_weight: float = 0.1
    peak_bonus_weight: float = 0.5
    peak_rank_mode: str = "softmax"   # 1012 민감도: softmax(0.73/0.27, 기본) | equal(0.5/0.5) | top1
    peak_residual_scale: float = 0.3  # 풀링이 켜졌을 때 잔차 가중 배수 (기본 0.3 → μ=0.03)
    peak_recent_patches: int = 0  # 0=기존 전체 패치; >0=가장 최근 N개 패치만 후보
    peak_min_separation: int = 0  # 0=기존 top-k; >0=선택 패치 시작점 간 최소 거리
    adaptive_peak_pool: bool = False  # 입력별로 peak token과 attention token의 혼합 비율 학습
    use_soft_peak_pool: bool = False  # 최근 상승 패치에 학습 가능한 attention bias 적용
    use_phase_peak_pool: bool = False  # 관측 ILI 수준·상승세·최근성에 따른 soft selection과 phase gate
    # --- 기타 구성요소 ---
    use_cross_var_attn: bool = True
    cross_var_d_feat: int = 16
    cross_var_n_heads: int = 2
    use_revin: bool = True
    revin_affine: bool = True
    use_multiscale_cnn: bool = True
    use_token_mixer: bool = True
    use_phase_injection: bool = True
    # --- 인덱스 ---
    delta_ili_idx: int = 0
    ili_idx: int = 0
    revin_target_idx: int = 0
    phase_feat_indices: List[int] = field(default_factory=list)
    # --- 연령군 임베딩 (pooled 학습) ---
    n_age_groups: int = 0
    age_emb_dim: int = 8
    # --- 보조 경보 헤드 (사전등록 D17 실험 3) ---
    # 회귀 출력과 별도로 "고ILI 구간 초과" 여부를 직접 학습하는 분류 헤드.
    # 출력 형태는 바꾸지 않고 로짓을 속성으로만 남긴다 → 예측·평가 경로는 그대로 동작한다.
    alarm_head: bool = False
    # --- tanh 스케일 ---
    tanh_alpha: float = 1.5
    tanh_gain: float = 1.2
    tanh_learnable: bool = True


class ScaledTanh(nn.Module):
    def __init__(self, alpha=1.0, gain=1.0, learnable=False):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)), requires_grad=learnable)
        self.gain = nn.Parameter(torch.tensor(float(gain)), requires_grad=learnable)
    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.gain


class MultiScaleCNNPatchEmbed(nn.Module):
    """8분기 멀티스케일 CNN (k=1,3,5,7 × dilation) → GAP → (B,P,D)"""
    def __init__(self, in_features, patch_len, d_model, dropout=0.1,
                 alpha=1.5, gain=1.2, learnable=True, multiscale=True):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            assert d_model % 8 == 0
            oc = d_model // 8
            specs = [(1,0,1),(3,1,1),(5,2,1),(7,3,1),(3,1,1),(3,2,2),(5,4,2),(3,3,3)]
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(in_features, oc, k, padding=p, dilation=d, bias=False),
                              ScaledTanh(alpha, gain, learnable))
                for k, p, d in specs])
        else:  # 단일 스케일 (ablation A12)
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(in_features, d_model, 3, padding=1, bias=False),
                              ScaledTanh(alpha, gain, learnable))])
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.GELU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                      # (B,P,L,F)
        B, P, L, F = x.shape
        h = x.reshape(B * P, L, F).permute(0, 2, 1)
        z = torch.cat([b(h) for b in self.branches], dim=1)
        z = self.act(self.bn(z))
        z = self.pool(z).squeeze(-1)
        return self.drop(z).view(B, P, -1)


class TokenConvMixer(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.dw = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.pw = nn.Conv1d(d_model, d_model, 1)
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.GELU(); self.drop = nn.Dropout(dropout)
    def forward(self, z):
        y = z.permute(0, 2, 1)
        y = self.drop(self.act(self.bn(self.pw(self.dw(y)))))
        return z + y.permute(0, 2, 1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)[:, :pe[:, 1::2].shape[1]]
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class AttnPool(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
    def forward(self, z, **kw):
        B, P, D = z.shape
        a = torch.softmax((self.q.expand(B, -1, -1) @ self.proj(z).transpose(1, 2)) / D**0.5, -1)
        return (a @ z).squeeze(1)


class PeakPreservingPool(nn.Module):
    """Attention pooling(추세) + top-k 피크 패치 가중평균(날카로운 피크). 벡터화 버전."""
    def __init__(self, d_model, peak_weight=0.3, delta_ili_idx=0, top_k=2, mode="softmax",
                 recent_patches=0, min_separation=0, adaptive=False):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.peak_weight, self.delta_ili_idx, self.top_k, self.mode = peak_weight, delta_ili_idx, top_k, mode
        self.recent_patches, self.min_separation = recent_patches, min_separation
        self.adaptive = adaptive
        if adaptive:
            # Start near the original 0.1 mixture, then let training decide
            # when the selected peak tokens add useful information.
            self.gate = nn.Linear(2 * d_model + 1, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -2.0)
    def forward(self, z, x_patches=None, **kw):
        B, P, D = z.shape
        a = torch.softmax((self.q.expand(B, -1, -1) @ self.proj(z).transpose(1, 2)) / D**0.5, -1)
        attn_pooled = (a @ z).squeeze(1)
        peak = peak_features(z, x_patches, self.delta_ili_idx, self.top_k, self.mode,
                             self.recent_patches, self.min_separation)
        if self.adaptive:
            recent_rise = x_patches[:, -1, :, self.delta_ili_idx].mean(1, keepdim=True)
            weight = torch.sigmoid(self.gate(torch.cat((attn_pooled, peak, recent_rise), dim=-1)))
            return (1 - weight) * attn_pooled + weight * peak
        return (1 - self.peak_weight) * attn_pooled + self.peak_weight * peak


class SoftPeakPool(nn.Module):
    """Learn a small, nonnegative rise bias instead of forcing top-2 tokens in."""
    def __init__(self, d_model, delta_ili_idx=0, recent_patches=6):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.delta_ili_idx = delta_ili_idx
        self.recent_patches = recent_patches
        # sigmoid(-2.944) * 2 ~= 0.1; strength can approach zero when
        # recent rise is uninformative, or increase when it helps.
        self.bias_logit = nn.Parameter(torch.tensor(-2.944439))

    def forward(self, z, x_patches=None, **kw):
        B, P, D = z.shape
        logits = (self.q.expand(B, -1, -1) @ self.proj(z).transpose(1, 2)) / D**0.5
        rise = x_patches[:, :, :, self.delta_ili_idx].mean(2)
        start = max(0, P - self.recent_patches)
        recent = rise[:, start:]
        scaled = (recent - recent.mean(1, keepdim=True)) / recent.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)
        bias = torch.zeros_like(rise)
        bias[:, start:] = torch.tanh(scaled)
        logits = logits + (2 * torch.sigmoid(self.bias_logit)) * bias.unsqueeze(1)
        return (torch.softmax(logits, -1) @ z).squeeze(1)


class PhasePeakPool(nn.Module):
    """Select recent peak evidence from observed inputs and gate it by epidemic phase.

    The selector sees scaled, publication-lagged ILI inputs before RevIN or
    cross-variable attention. It softly weights recent tokens, avoiding an
    unstable hard top-2 choice among highly overlapping patches.
    """
    def __init__(self, d_model, ili_idx, delta_idx, recent_patches=6):
        super().__init__()
        self.attn = AttnPool(d_model)
        self.ili_idx = ili_idx
        self.delta_idx = delta_idx
        self.recent_patches = recent_patches
        self.score_weight = nn.Parameter(torch.tensor([1.0, 0.5, 0.5]))
        self.gate = nn.Linear(3, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.1)
        self.last_gate = None

    def forward(self, z, x_patches=None, **kw):
        if x_patches is None:
            raise ValueError("PhasePeakPool requires observed input patches")
        attn = self.attn(z)
        n = min(self.recent_patches, z.shape[1])
        xp = x_patches[:, -n:]
        rise = xp[..., self.delta_idx].mean(dim=2)
        level = xp[..., self.ili_idx].mean(dim=2)
        rise = (rise - rise.mean(1, keepdim=True)) / rise.std(1, keepdim=True, unbiased=False).clamp_min(0.1)
        level = (level - level.mean(1, keepdim=True)) / level.std(1, keepdim=True, unbiased=False).clamp_min(0.1)
        recency = torch.linspace(0, 1, n, device=z.device, dtype=z.dtype).expand_as(rise)
        weights = torch.nn.functional.softplus(self.score_weight)
        score = weights[0] * rise + weights[1] * level + weights[2] * recency
        peak = (torch.softmax(score, dim=1).unsqueeze(-1) * z[:, -n:]).sum(dim=1)

        # All phase inputs are available at the forecast origin under P1b.
        last = x_patches[:, -1, -1]
        recent_delta = x_patches[:, -1, :, self.delta_idx].mean(dim=1)
        phase = torch.stack((last[:, self.ili_idx], last[:, self.delta_idx], recent_delta), dim=1)
        gate = 0.3 * torch.sigmoid(self.gate(phase.clamp(-5, 5)))
        self.last_gate = gate.detach()
        return (1 - gate) * attn + gate * peak


class PeakAwareAttnPool(nn.Module):
    def __init__(self, d_model, peak_bonus_weight=0.5, delta_ili_idx=0):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.detector = nn.Sequential(nn.Linear(d_model, d_model // 4), nn.GELU(),
                                      nn.Linear(d_model // 4, 1), nn.Sigmoid())
        self.w, self.delta_ili_idx = peak_bonus_weight, delta_ili_idx
    def forward(self, z, x_patches=None, **kw):
        B, P, D = z.shape
        base = (self.q.expand(B, -1, -1) @ self.proj(z).transpose(1, 2)) / D**0.5
        if x_patches is not None:
            m = x_patches[:, :, :, self.delta_ili_idx].mean(2)
            mn, mx = m.min(1, keepdim=True)[0], m.max(1, keepdim=True)[0]
            bonus = ((m - mn) / (mx - mn + 1e-8)).unsqueeze(1)
        else:
            bonus = self.detector(z).squeeze(-1).unsqueeze(1)
        return (torch.softmax(base + self.w * bonus, -1) @ z).squeeze(1)


def peak_features(z, x_patches, delta_idx, top_k=2, mode="softmax",
                  recent_patches=0, min_separation=0):
    """delta_ili가 큰 상위 k개 패치 특징의 가중평균 (벡터화)."""
    B, P, D = z.shape
    k = min(top_k, P)
    if x_patches is not None:
        score = x_patches[:, :, :, delta_idx].mean(2)          # (B,P)
    else:
        score = z.norm(dim=-1)
    if recent_patches > 0:
        start = max(0, P - recent_patches)
        score = score.masked_fill(torch.arange(P, device=z.device)[None, :] < start, -torch.inf)
    if min_separation > 0 and k > 1:
        # Greedy non-overlapping selection. A candidate with no second patch
        # far enough away falls back to the first token alone.
        work = score.clone()
        pos = torch.arange(P, device=z.device)[None, :]
        selected, valid = [], []
        for _ in range(k):
            value, pos_idx = work.max(dim=1)
            selected.append(pos_idx)
            valid.append(torch.isfinite(value))
            work = work.masked_fill((pos - pos_idx[:, None]).abs() < min_separation, -torch.inf)
        idx = torch.stack(selected, dim=1)
        valid = torch.stack(valid, dim=1)
    else:
        value, idx = torch.topk(score, k=k, dim=1)              # existing default
        valid = torch.isfinite(value)
    gathered = torch.gather(z, 1, idx.unsqueeze(-1).expand(-1, -1, D))  # (B,k,D)
    if mode == "top1":
        return gathered[:, 0]
    if mode == "equal":
        return gathered.mean(1)
    w = torch.softmax(torch.arange(k, device=z.device, dtype=z.dtype).flip(0), 0)
    w = w[None, :] * valid.to(z.dtype)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return (gathered * w.unsqueeze(-1)).sum(1)


class CrossVarAttn(nn.Module):
    def __init__(self, n_feat, patch_len, d_feat=16, n_heads=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(patch_len, d_feat)
        self.attn = nn.MultiheadAttention(d_feat, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_feat)
        self.out = nn.Linear(d_feat, patch_len)
        self.gate = nn.Parameter(torch.zeros(1))
    def forward(self, x):                       # (B,P,L,F)
        B, P, L, F = x.shape
        t = self.embed(x.reshape(B * P, L, F).permute(0, 2, 1))
        t = self.norm(t + self.attn(t, t, t)[0])
        o = self.out(t).permute(0, 2, 1).reshape(B, P, L, F)
        return x + torch.tanh(self.gate) * o


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True):
        super().__init__()
        self.eps, self.affine = eps, affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta = nn.Parameter(torch.zeros(num_features))
        self._mean = self._std = None
    def normalize(self, x, std_floor: float = 0.25):
        self._mean = x.mean(1, keepdim=True).detach()
        # std 하한: 평탄 구간에서 std→0 시 역변환 폭주 방지
        self._std = x.std(1, keepdim=True).clamp_min(std_floor).add(self.eps).detach()
        x = (x - self._mean) / self._std
        return x * self.gamma + self.beta if self.affine else x
    def denormalize(self, x, ch):
        if self.affine:
            x = (x - self.beta[ch]) / (self.gamma[ch] + self.eps)
        return x * self._std[:, 0, ch].unsqueeze(1) + self._mean[:, 0, ch].unsqueeze(1)


class PeakAwarePatchTST(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        F, D = cfg.in_features, cfg.d_model
        self.cross_var = (CrossVarAttn(F, cfg.patch_len, cfg.cross_var_d_feat,
                                       cfg.cross_var_n_heads, cfg.dropout * 0.5)
                          if cfg.use_cross_var_attn else None)
        self.embed = MultiScaleCNNPatchEmbed(F, cfg.patch_len, D, cfg.dropout * 0.5,
                                             cfg.tanh_alpha, cfg.tanh_gain, cfg.tanh_learnable,
                                             multiscale=cfg.use_multiscale_cnn)
        self.mixer = (nn.Sequential(TokenConvMixer(D, cfg.dropout), TokenConvMixer(D, cfg.dropout))
                      if cfg.use_token_mixer else nn.Identity())
        self.posenc = PositionalEncoding(D)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(D, cfg.n_heads, cfg.ff_dim, cfg.dropout,
                                       batch_first=True, activation="gelu"),
            num_layers=cfg.n_layers)

        if cfg.use_peak_aware_attention:
            self.pool = PeakAwareAttnPool(D, cfg.peak_bonus_weight, cfg.delta_ili_idx)
        elif cfg.use_phase_peak_pool:
            self.pool = PhasePeakPool(D, cfg.ili_idx, cfg.delta_ili_idx,
                                      cfg.peak_recent_patches or 6)
        elif cfg.use_soft_peak_pool:
            self.pool = SoftPeakPool(D, cfg.delta_ili_idx, cfg.peak_recent_patches or 6)
        elif cfg.use_peak_preserving_pool:
            self.pool = PeakPreservingPool(D, cfg.peak_pool_weight, cfg.delta_ili_idx,
                                           mode=cfg.peak_rank_mode,
                                           recent_patches=cfg.peak_recent_patches,
                                           min_separation=cfg.peak_min_separation,
                                           adaptive=cfg.adaptive_peak_pool)
        else:
            self.pool = AttnPool(D)

        n_phase = len(cfg.phase_feat_indices) if cfg.use_phase_injection else 0
        extra = n_phase + (cfg.age_emb_dim if cfg.n_age_groups > 0 else 0)
        self.age_emb = nn.Embedding(cfg.n_age_groups, cfg.age_emb_dim) if cfg.n_age_groups > 0 else None
        self.ctx_proj = nn.Sequential(nn.Linear(D + extra, D), nn.GELU()) if extra > 0 else None

        mlp, ind = [], D
        for h in cfg.head_hidden[:2]:
            mlp += [nn.Linear(ind, h), nn.GELU(), nn.Dropout(cfg.dropout)]; ind = h
        mlp.append(nn.Linear(ind, cfg.pred_len))
        self.head = nn.Sequential(*mlp)
        self.out_scale = nn.Parameter(torch.tensor(1.0))

        ph = max(16, D // 2)
        self.peak_branch = nn.Sequential(nn.Linear(D, ph), nn.GELU(), nn.Dropout(cfg.dropout),
                                         nn.Linear(ph, cfg.pred_len))
        self.peak_alpha = nn.Parameter(torch.tensor(0.1))
        self.alarm = nn.Linear(D, cfg.pred_len) if cfg.alarm_head else None
        self._alarm_logits = None
        self.revin = RevIN(F, affine=cfg.revin_affine) if cfg.use_revin else None

    def forward(self, x, age_idx=None):        # x: (B,P,L,F)
        cfg = self.cfg
        observed_patches = x
        if self.revin is not None:
            # 고유 시간축(패치 중복 제거) 기준으로 통계 산출 → 겹침 가중 왜곡 방지
            B, P, L, F = x.shape
            uniq = torch.cat([x[:, 0], x[:, 1:, -1]], dim=1) if P > 1 else x[:, 0]
            self.revin.normalize(uniq)
            mu, sd = self.revin._mean, self.revin._std
            xn = (x - mu.unsqueeze(1)) / sd.unsqueeze(1)
            if self.revin.affine:
                xn = xn * self.revin.gamma + self.revin.beta
            x = xn
        if self.cross_var is not None:
            x = self.cross_var(x)
        z = self.encoder(self.posenc(self.mixer(self.embed(x))))

        pooled = self.pool(z, x_patches=observed_patches if cfg.use_phase_peak_pool else x)
        if cfg.peak_residual_weight > 0:
            pf = peak_features(z, x, cfg.delta_ili_idx, mode=cfg.peak_rank_mode,
                               recent_patches=cfg.peak_recent_patches,
                               min_separation=cfg.peak_min_separation)
            w = cfg.peak_residual_weight * (cfg.peak_residual_scale if cfg.use_peak_preserving_pool else 1.0)
            pooled = pooled + w * pf

        ctx = [pooled]
        if cfg.use_phase_injection and cfg.phase_feat_indices:
            ctx.append(x[:, -1, :, cfg.phase_feat_indices].mean(1))
        if self.age_emb is not None and age_idx is not None:
            ctx.append(self.age_emb(age_idx))
        h = self.ctx_proj(torch.cat(ctx, -1)) if self.ctx_proj is not None else pooled

        self._alarm_logits = self.alarm(h) if self.alarm is not None else None
        out = self.head(h) * self.out_scale + self.peak_alpha * self.peak_branch(h)
        if self.revin is not None:
            out = self.revin.denormalize(out, cfg.revin_target_idx)
        return out


def patchify(x, patch_len, stride):
    """(B, L, F) → (B, P, patch_len, F)"""
    return x.unfold(1, patch_len, stride).permute(0, 1, 3, 2)
