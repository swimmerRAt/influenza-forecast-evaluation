"""Cola-GNN(저자 공개 구현)을 우리 폴드·우리 프로토콜로 실행한다 (사전등록 D20).

왜 저자 구현인가
  역학 특화 비교모델을 우리가 다시 짜면 "베이스라인을 제대로 돌렸느냐"는 반론을 막을 수 없다.
  모델 정의는 저자 파일(src/vendor/colagnn)을 **고치지 않고** 그대로 쓰고,
  우리는 자료를 만들어 넣기만 한다.

우리가 맞추는 것 (다른 비교모델과 동일)
  · 같은 nested 4분할, 같은 폴드
  · 발표 지연 d주 — 원점 t에서 창은 y(t-d)까지만 보고 y(t+h)를 맞춘다
  · cal·test 예측을 저장한다 (eval_ext가 cal에서 경보 임계를 맞춘다)

저자 설정을 그대로 둔 것
  window 20, n_hidden 20, k 10, dropout 0.2, RNN, 1층, Adam(1e-3, wd 5e-4), L1 손실
  Cola-GNN은 호라이즌마다 모델을 따로 학습한다 → h=1..4를 각각 학습한다.
  입력은 ILI 단변량이다(저자 설계). 검출률·기온은 쓰지 않는다.

연령군을 지역 노드로 둔다. 지리 인접이 없으므로 인접행렬은 완전그래프(전부 1)다.
"""
import sys, time, types
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "colagnn"))
from dataset import load_panel, AGE_GROUPS, MAX_H, TARGET
from splits import make_folds
import protocol as P
from train import RES
# 저자 파일을 **파일 경로로** 불러온다.
# 그냥 `import models` 하면 우리 src/models.py 가 이미 sys.modules에 올라가 있어 그쪽이 잡힌다.
def _load_author_models():
    import importlib.util
    vd = HERE / "vendor" / "colagnn"
    spec = importlib.util.spec_from_file_location("colagnn_models", vd / "models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CG = _load_author_models()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW, EPOCHS, PATIENCE, BATCH = 20, 1500, 200, 32


def _args():
    return types.SimpleNamespace(window=WINDOW, horizon=1, dropout=0.2, n_hidden=20, k=10,
                                 rnn_model="RNN", n_layer=1, bi=False,
                                 cuda=(DEVICE == "cuda"))


def _data_obj(m):
    adj = torch.ones(m, m)                             # 연령군은 모두 상호작용 가능 → 완전그래프
    return types.SimpleNamespace(m=m, d=m, adj=adj, orig_adj=adj.to(DEVICE))


def _panel():
    """(T, 6) ILI 행렬·날짜·시즌·유효표시. 연령군을 열로 세운다."""
    df = load_panel()
    piv = df.pivot_table(index="date", columns="age_group", values=TARGET)[AGE_GROUPS]
    meta = df.groupby("date").agg(season=("season", "first"), valid=("valid", "all"))
    meta = meta.reindex(piv.index)
    return (piv.to_numpy(float), piv.index.to_numpy(),
            meta.season.to_numpy(int), meta.valid.to_numpy(bool))


def _pools(fold, season, valid):
    """시즌 배정에서 split별 시점 인덱스를 만든다 (FoldData와 같은 규칙)."""
    import numpy as _np
    sel = lambda m: _np.where(m & valid)[0]
    return {"train": sel(_np.isin(season, list(fold.train_seasons))),
            "val":   sel(season == fold.val_season),
            "cal":   sel(season == fold.cal_season) if fold.cal_season is not None
                     else _np.array([], int),
            "test":  sel(season == fold.test_season)}


def _sets(Y, idx_by_split, h, d):
    """원점 t의 창은 y[t-d-W+1 : t-d+1], 타깃은 y[t+h]. 타깃이 해당 split에 있을 때만 채택."""
    T = len(Y)
    out = {}
    for name, pool in idx_by_split.items():
        ps, X, y, tg = set(int(i) for i in pool), [], [], []
        for t in range(WINDOW + d, T - h):
            if (t + h) not in ps:
                continue
            w = Y[t - d - WINDOW + 1: t - d + 1]
            if not np.isfinite(w).all() or not np.isfinite(Y[t + h]).all():
                continue
            X.append(w); y.append(Y[t + h]); tg.append(t + h)
        out[name] = (np.array(X), np.array(y), np.array(tg, int))
    return out


def run_fold(fold, proto, seed, Y, dates, season, valid):
    d = P.PROTOCOLS[proto]["ili"]
    pools = _pools(fold, season, valid)
    rows = []
    for h in range(1, MAX_H + 1):
        S = _sets(Y, pools, h, d)
        if any(len(S[k][0]) < 10 for k in ("train", "val", "test")):
            continue
        tr = S["train"][0]
        mn, mx = tr.min((0, 1)), tr.max((0, 1))         # 저자 방식: 학습 구간 min-max
        nz = lambda a: (a - mn) / (mx - mn + 1e-12)
        dz = lambda a: a * (mx - mn + 1e-12) + mn
        torch.manual_seed(seed); np.random.seed(seed)
        a = _args(); a.horizon = h
        model = CG.cola_gnn(a, _data_obj(len(AGE_GROUPS))).to(DEVICE)
        opt = torch.optim.Adam(filter(lambda p_: p_.requires_grad, model.parameters()),
                               lr=1e-3, weight_decay=5e-4)
        TT = lambda A: torch.tensor(A, dtype=torch.float32, device=DEVICE)
        Xtr, Ytr = TT(nz(S["train"][0])), TT(nz(S["train"][1]))
        Xva, Yva = TT(nz(S["val"][0])), TT(nz(S["val"][1]))
        best, bstate, bad = np.inf, None, 0
        n = len(Xtr)
        for _ in range(EPOCHS):
            model.train()
            perm = torch.randperm(n, device=DEVICE)
            for i in range(0, n, BATCH):
                b = perm[i:i + BATCH]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                F.l1_loss(model(Xtr[b])[0], Ytr[b]).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                v = float(F.l1_loss(model(Xva)[0], Yva))
            if v < best - 1e-6:
                best, bstate, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        if bstate:
            model.load_state_dict(bstate)
        model.eval()
        for split in ("cal", "test"):
            X, y, tg = S[split]
            if len(X) == 0:
                continue
            with torch.no_grad():
                p = dz(model(TT(nz(X)))[0].cpu().numpy())
            p = np.clip(p, 0, 2 * np.nanmax(tr))
            for i, ti in enumerate(tg):
                for ai, ag in enumerate(AGE_GROUPS):
                    rows.append(dict(model="colagnn__A_mse", fold=fold.fold_id, age_group=ag,
                                     horizon=h, target_idx=int(ti), split=split,
                                     date=pd.Timestamp(dates[ti]), y_true=float(y[i, ai]),
                                     y_pred=float(p[i, ai]), seed=seed, family="colagnn",
                                     condition="A_mse", loss="l1", lam=0.0, q=np.nan,
                                     protocol=proto))
    return rows


def main(proto="P1b_realtime", seeds=(0, 1, 2)):
    Y, dates, season, valid = _panel()
    rows, t0 = [], time.time()
    for fold in make_folds(nested=True):
        for s in seeds:
            rows += run_fold(fold, proto, s, Y, dates, season, valid)
        print(f"  {fold.fold_id} 완료 ({time.time()-t0:.0f}s, 누적 {len(rows)})", flush=True)
    df = pd.DataFrame(rows)
    p = RES / f"preds_losszoo_{proto}_colagnn.csv"
    df.to_csv(p, index=False)
    te = df[df.split == "test"]
    print(f"저장 → {p.name} ({len(df)} rows) | test MAE {np.abs(te.y_pred-te.y_true).mean():.3f}")
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P1b_realtime")
