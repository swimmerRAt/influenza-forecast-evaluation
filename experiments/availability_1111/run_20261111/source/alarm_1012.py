"""보정 고정(점예측) 상태에서 경보 방식 비교. 모든 기준은 보정 시즌 FAR=0.15 로 적합, 테스트에 1회 적용."""
import numpy as np, pandas as pd, eval_1006 as V, eval_ext as E
pd.set_option("display.width", 230)
d, ctx, keep, s1 = V.build_common()
ARMS = [f"peakaware_cj_A{i} / valsel@ens5" for i in (1, 2, 3, 4)]
K = ["fold", "age_group", "horizon", "date", "split"]
e4 = d[d.model_id.isin(ARMS)].groupby(K, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
e4["thr"] = [ctx[(f, a)]["alarm"] for f, a in zip(e4.fold, e4.age_group)]
e4["sd"] = [ctx[(f, a)]["sd"] for f, a in zip(e4.fold, e4.age_group)]
G = np.round(np.arange(0.80, 1.41, 0.02), 2)
cal = e4[e4.split == "cal"]
sm = lambda g, k: (np.abs(k * g.y_pred - g.y_true) / g.sd).groupby(g.age_group).mean().mean()
kfh = {(f, h): G[np.argmin([sm(cal[(cal.fold == f) & (cal.horizon == h)], k) for k in G])] for f in cal.fold.unique() for h in (1, 2, 3, 4)}
e4["y_rec"] = e4.y_pred * [kfh[(f, h)] for f, h in zip(e4.fold, e4.horizon)]
lab = e4.y_true >= e4.thr

def fit_mult(sig, mask):
    """mask 행(보정 시즌)에서 FAR(sig≥m·thr | 음성)=0.15 가 되는 m."""
    s, t, l = sig[mask], e4.thr[mask], lab[mask]
    lo, hi = 0.2, 5.0
    for _ in range(50):
        m = (lo + hi) / 2; far = ((s >= m * t) & ~l).sum() / max((~l).sum(), 1)
        lo, hi = (m, hi) if far > 0.15 else (lo, m)
    return (lo + hi) / 2

def score(alarm, name):
    te = (e4.split == "test")
    r = []
    for f in sorted(e4.fold.unique()):
        m = te & (e4.fold == f); l = lab[m]; a = alarm[m]
        r.append(((a & l).sum() / max(l.sum(), 1), (a & ~l).sum() / max((~l).sum(), 1)))
    r = np.array(r); return dict(method=name, recall=r[:, 0].mean(), test_FAR=r[:, 1].mean())

iscal = e4.split == "cal"; rows = []
for sig_name in ["y_rec", "y_pred"]:
    sig = e4[sig_name]
    m = fit_mult(sig, iscal); rows.append(score(sig >= m * e4.thr, f"{sig_name}: 단일 기준"))
    a = pd.Series(False, index=e4.index)
    for f in e4.fold.unique():
        mf = fit_mult(sig, iscal & (e4.fold == f)); idx = e4.fold == f; a[idx] = sig[idx] >= mf * e4.thr[idx]
    rows.append(score(a, f"{sig_name}: 폴드별 기준"))
    a = pd.Series(False, index=e4.index)
    for h in (1, 2, 3, 4):
        mh = fit_mult(sig, iscal & (e4.horizon == h)); idx = e4.horizon == h; a[idx] = sig[idx] >= mh * e4.thr[idx]
    rows.append(score(a, f"{sig_name}: 호라이즌별 기준"))
# 확률 경보: 보정 시즌 표준화 잔차(폴드×호라이즌) 경험분포로 P(y ≥ thr)
p = pd.Series(np.nan, index=e4.index)
for (f, h), g in e4.groupby(["fold", "horizon"]):
    c = g[g.split == "cal"]; res = ((c.y_true - c.y_rec) / c.sd).values
    need = ((g.thr - g.y_rec) / g.sd).values
    p[g.index] = [(res >= n).mean() for n in need]
lo, hi = 0.0, 1.0
for _ in range(50):
    q = (lo + hi) / 2; far = ((p[iscal] >= q) & ~lab[iscal]).sum() / max((~lab[iscal]).sum(), 1)
    lo, hi = (q, hi) if far > 0.15 else (lo, q)
rows.append(score(p >= (lo + hi) / 2, "확률 경보(보정 출력+보정 잔차)"))
print(pd.DataFrame(rows).round(3).to_string(index=False))
