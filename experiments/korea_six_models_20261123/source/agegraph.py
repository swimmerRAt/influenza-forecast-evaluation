"""연령군 그래프 예측모델 — 역학 특화 딥러닝 비교모델 (사전등록 D20).

왜 이 모델인가
  독감은 연령군 사이를 옮겨 다닌다. 학령기 아동이 먼저 오르고 성인·고령층이 뒤따르는 식이다.
  기존 비교모델은 연령군을 각각 독립된 시계열로 본다. 이 모델은 **연령군 6개를 그래프 노드로
  두고 노드 사이의 전파 가중치를 학습**한다 (Cola-GNN 계열).

설계
  노드별 시간 인코더 : 1D 합성곱 + GRU  → 노드 표현 h_i
  인접행렬           : A_ij = softmax_j( v·tanh(W[h_i ; h_j]) )   — 학습으로 얻는다
  전파               : h'_i = h_i + Σ_j A_ij h_j
  예측 헤드          : h'_i → H주 예측 (앵커 잔차)

같은 조건 유지
  · 같은 폴드·같은 발표지연·같은 앵커 방식
  · 원점에서 알려진 마지막 ILI 대비 잔차를 예측한다 (제안 모델과 동일)
  · 출력 형식은 손실 대조 파일과 같다 → eval_ext가 그대로 읽는다
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FoldData, FEATURES, AGE_GROUPS, MAX_H
from splits import make_folds
import protocol as P
from train import RES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
A, F, L, H = len(AGE_GROUPS), len(FEATURES), 16, MAX_H
ILI = FEATURES.index("ili")
EPOCHS, PATIENCE, LR = 300, 30, 1e-3


class AgeGraph(nn.Module):
    def __init__(self, d=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(F, d, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(d, d, 3, padding=1), nn.GELU())
        self.gru = nn.GRU(d, d, batch_first=True)
        self.att = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Linear(d, 1))
        self.gate = nn.Parameter(torch.zeros(1))          # 전파 기여를 0에서 시작
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, H))

    def forward(self, x):                                  # x: (B, A, L, F)
        B = x.size(0)
        z = x.reshape(B * A, L, F).transpose(1, 2)
        z = self.conv(z).transpose(1, 2)
        h = self.gru(z)[1][-1].reshape(B, A, -1)           # (B, A, d)
        hi = h.unsqueeze(2).expand(-1, -1, A, -1)
        hj = h.unsqueeze(1).expand(-1, A, -1, -1)
        adj = torch.softmax(self.att(torch.cat([hi, hj], -1)).squeeze(-1), dim=-1)
        h = h + torch.tanh(self.gate) * torch.bmm(adj, h)  # 연령군 간 전파
        return self.head(h)                                # (B, A, H)


def _aligned(fds, split):
    """연령군 6개의 윈도우를 **같은 원점**으로 맞춘다. 한 곳이라도 빠진 원점은 버린다."""
    per = {}
    for a, fd in enumerate(fds):
        o, Xw, Yw = fd.windows(split)
        per[a] = {int(t): (Xw[i], Yw[i]) for i, t in enumerate(o)}
    common = sorted(set.intersection(*[set(v) for v in per.values()])) if per else []
    if not common:
        return None
    X = np.stack([[per[a][t][0] for a in range(A)] for t in common])     # (N,A,L,F)
    Y = np.stack([[per[a][t][1] for a in range(A)] for t in common])     # (N,A,H)
    anc = X[:, :, -1, ILI]                                              # (N,A) 원점의 마지막 ILI
    return np.array(common), X, Y, anc


def run_fold(fold, proto, seed):
    fds = [FoldData(fold, ag, seq_len=L, lag_map=P.lag_map_of(proto)) for ag in AGE_GROUPS]
    D = {s: _aligned(fds, s) for s in ("train", "val", "cal", "test")}
    if any(D[s] is None for s in D):
        return []
    torch.manual_seed(seed); np.random.seed(seed)
    mu = D["train"][1].mean((0, 1, 2)); sd = D["train"][1].std((0, 1, 2)) + 1e-8
    rmu = (D["train"][2] - D["train"][3][..., None]).mean()
    rsd = (D["train"][2] - D["train"][3][..., None]).std() + 1e-8
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=DEVICE)
    R = lambda Y, anc: torch.tensor((Y - anc[..., None] - rmu) / rsd,
                                    dtype=torch.float32, device=DEVICE)
    m = AgeGraph().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-3)
    Xtr, Ytr = T(D["train"][1]), R(D["train"][2], D["train"][3])
    Xva, Yva = T(D["val"][1]), R(D["val"][2], D["val"][3])
    best, bstate, bad = np.inf, None, 0
    for _ in range(EPOCHS):
        m.train(); opt.zero_grad()
        nn.functional.mse_loss(m(Xtr), Ytr).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            v = float((m(Xva) - Yva).abs().mean())
        if v < best - 1e-5:
            best, bstate, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if bstate:
        m.load_state_dict(bstate)
    m.eval()

    out = []
    ymax = np.nanmax(D["train"][2])
    for split in ("val", "cal", "test"):
        o, X, Y, anc = D[split]
        with torch.no_grad():
            p = m(T(X)).cpu().numpy() * rsd + rmu + anc[..., None]
        p = np.clip(p, 0, 2 * ymax)
        for i, t in enumerate(o):
            for a, ag in enumerate(AGE_GROUPS):
                for h in range(H):
                    out.append(dict(model="agegraph__A_mse", fold=fold.fold_id, age_group=ag,
                                    horizon=h + 1, target_idx=int(t + h + 1), split=split,
                                    date=pd.Timestamp(fds[a].dates[t + h + 1]),
                                    y_true=float(Y[i, a, h]), y_pred=float(p[i, a, h]),
                                    seed=seed, family="agegraph", condition="A_mse",
                                    loss="mse", lam=0.0, q=np.nan, protocol=proto))
    return out


def main(proto="P1b_realtime", seeds=(0, 1, 2)):
    folds = make_folds(nested=True)
    rows, t0 = [], time.time()
    for fold in folds:
        for s in seeds:
            rows += run_fold(fold, proto, s)
        print(f"  {fold.fold_id} 완료 ({time.time()-t0:.0f}s, 누적 {len(rows)})", flush=True)
    d = pd.DataFrame(rows)
    p = RES / f"preds_losszoo_{proto}_agegraph.csv"
    d.to_csv(p, index=False)
    v = d[d.split == "test"]
    print(f"저장 → {p.name} ({len(d)} rows) | test MAE {np.abs(v.y_pred-v.y_true).mean():.3f}")
    return d


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1b_realtime")
