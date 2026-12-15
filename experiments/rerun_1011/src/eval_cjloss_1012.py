"""§7 판정: 큰 코퍼스 4팔 평균(E4) × 손실 {A_mse, weight_hi, pinball75}. 점예측=보정(폴드×호라이즌 배율, 보정 시즌), 경보=후보 신호.
선택은 튜닝(val) 시즌으로만. 테스트는 보고만."""
import numpy as np, pandas as pd, rank_p1b as R, eval_ext as E
from train import RES
pd.set_option("display.width", 230)
ctx = E._fold_ctx(); K = ["fold", "age_group", "horizon", "date", "split"]
dl = R._load_dl("P1b_realtime")
ARMS = [f"peakaware_cj_A{i}" for i in (1, 2, 3, 4)]; LOSS = {"A_mse": "MSE", "weight_hi_L0.4": "상위꼬리가중", "C_pinball75": "분위수75"}
x = dl[dl.family.isin(ARMS) & dl.condition.isin(LOSS) & dl.split.isin(["val", "cal", "test"])]
e = R._ensemble(x)
for c in ("family", "condition", "fold", "age_group", "split"):
    e[c] = e[c].astype(str); x[c] = x[c].astype(str)
ns = x.groupby(["family", "condition"]).seed.nunique(); assert (ns == 5).all(), ns
E4 = e.groupby(K + ["condition"], as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
cnt = E4.groupby(K).condition.nunique(); E4 = E4.set_index(K).loc[cnt[cnt == 3].index].reset_index()
E4["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(E4.fold, E4.age_group)]; E4["thr"] = [ctx[(f, a)]["alarm"] for f, a in zip(E4.fold, E4.age_group)]
G = np.round(np.arange(0.80, 1.41, 0.02), 2)
def smae(g, col="y_pred", k=1.0):
    z = np.abs(k * g[col] - g.y_true) / g.sd
    return z.groupby([g.fold, g.age_group, g.horizon]).mean().groupby(level=0).mean().mean()
rows = []
sig = {}
for c, nm in LOSS.items():
    g = E4[E4.condition == c].copy(); cal = g[g.split == "cal"]
    kfh = {(f, h): G[np.argmin([smae(cal[(cal.fold == f) & (cal.horizon == h)], k=k) for k in G])] for f in cal.fold.unique() for h in (1, 2, 3, 4)}
    g["y_rec"] = g.y_pred * [kfh[(f, h)] for f, h in zip(g.fold, g.horizon)]
    sig[nm] = g
    rows.append(dict(loss=nm, val_sMAE_raw=smae(g[g.split == "val"]), val_sMAE_recal=smae(g[g.split == "val"], "y_rec"),
                     test_sMAE_raw=smae(g[g.split == "test"]), test_sMAE_recal=smae(g[g.split == "test"], "y_rec")))
P = pd.DataFrame(rows); print("== 점예측 (E4, 보정 적용)"); print(P.round(4).to_string(index=False))

def alarm_eval(g, col):
    lab = g.y_true >= g.thr; cal = g.split == "cal"
    lo, hi = 0.2, 5.0
    for _ in range(50):
        m = (lo + hi) / 2; far = ((g[col] >= m * g.thr) & ~lab & cal).sum() / max((~lab & cal).sum(), 1)
        lo, hi = (m, hi) if far > 0.15 else (lo, m)
    a = g[col] >= (lo + hi) / 2 * g.thr; out = {}
    for s in ("val", "test"):
        r = []
        for f in sorted(g.fold.unique()):
            mm = (g.split == s) & (g.fold == f); l = lab[mm]
            r.append(((a[mm] & l).sum() / max(l.sum(), 1), (a[mm] & ~l).sum() / max((~l).sum(), 1)))
        r = np.array(r); out[f"{s}_recall"] = r[:, 0].mean(); out[f"{s}_FAR"] = r[:, 1].mean()
    return out
A = [dict(signal=f"{nm} {col}", **alarm_eval(g, col)) for nm, g in sig.items() for col in ("y_pred", "y_rec")]
A = pd.DataFrame(A).sort_values("val_recall", ascending=False); print("\n== 경보 신호 (보정 시즌 FAR 0.15 기준)"); print(A.round(3).to_string(index=False))
best_p = P.sort_values("val_sMAE_recal").iloc[0].loss; best_a = A.iloc[0].signal
print("\n선택(튜닝 규칙): 점예측 =", best_p, "| 경보 신호 =", best_a)
P.to_csv(RES / "cjloss_1012_point.csv", index=False); A.to_csv(RES / "cjloss_1012_alarm.csv", index=False)
