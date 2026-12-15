"""JAEHONG Major 7: 외부 18개국 국가별 표와 국가 간 의존성 민감도.

입력: results/external_preds_p1b_1103.csv (q1103_external.sh, 원고 표 VII과 같은 설정 + 점 예측 저장)
국가별 표 (모델별, 시드 평균 예측 기준)
  학습 기간·주 수·윈도우 수, 테스트 시즌, 테스트 윈도우 수, 사건 수(y ≥ 학습 q75), 보정 FAR 임계에서의 recall/FAR,
  sMAE, AUC, 사전학습 효과 Δ(pre − nopre)의 sMAE·recall·AUC와 95% 구간
  구간: 테스트 원점(주) 이동블록 부트스트랩, 블록 4주, 2000회, 호라이즌 4개를 같은 원점으로 함께 재표집.
국가 간 의존성
  (a) 국가 단위 대응 t (원고 방식), (b) 테스트 시즌 ILI 곡선의 국가 쌍 상관 평균 ρ̄ →
      설계효과 1 + (n−1)ρ̄ 로 유효 국가 수와 보정 SE·구간 (보수적 민감도),
  (c) 유럽 16개국을 하나의 군집으로 묶은 군집 부트스트랩(군집 = 유럽, 홍콩, 미국 대신 국가를 유지하되
      유럽 국가는 한 번에 같이 뽑는 2단계: 유럽 블록 평균 1개 + 비유럽 국가) — 군집 수가 작아 기술적으로만 보고.
출력: results/ext_country_1103_{table,pretrain_effect,dependence}.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train import RES

NONEU = {"HongKong", "USA"}
PAIRS = [("peakaware_nocross_pre", "peakaware_nocross"), ("lstm_pre", "lstm"), ("dlinear_pre", "dlinear")]


def far_mult(m):
    """원 실험과 같은 보정 시즌 배수를 시드별로 저장했으므로 시드 평균 배수를 쓴다."""
    return float(np.mean(m))


def metrics(g):
    thr, tm, sd = g.alarm_thr.iloc[0], g.thr_mult.iloc[0], g.sd_c.iloc[0]
    lab = g.y_true.values >= thr; al = g.y_pred.values >= thr * tm
    r = dict(smae=float(g.groupby("horizon").apply(lambda x: (x.y_pred - x.y_true).abs().mean()).mean() / sd),
             events=int(lab.sum()), n_points=len(g))
    if lab.any() and (~lab).any():
        r.update(recall=float((al & lab).sum() / lab.sum()), far=float((al & ~lab).sum() / (~lab).sum()),
                 auc=float(np.mean([roc_auc_score(x.y_true >= thr, x.y_pred)
                                    for _, x in g.groupby("horizon") if (x.y_true >= thr).std() > 0])))
    return r


def ens(d):
    k = ["country", "model", "horizon", "origin"]
    return d.groupby(k, as_index=False).agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"),
                                            alarm_thr=("alarm_thr", "first"), thr_mult=("thr_mult", "mean"),
                                            sd_c=("sd_c", "first"))


def boot_delta(a, b, B=2000, block=4, seed=0):
    o = np.sort(a.origin.unique()); n = len(o)
    ga = {x: g for x, g in a.groupby("origin")}; gb = {x: g for x, g in b.groupby("origin")}
    rng = np.random.default_rng(seed); st = np.arange(max(n - block + 1, 1)); out = []
    for _ in range(B):
        pick = np.concatenate([o[s:s + block] for s in rng.choice(st, int(np.ceil(n / block)))])[:n]
        A = pd.concat([ga[x] for x in pick]); Bb = pd.concat([gb[x] for x in pick])
        ma, mb = metrics(A), metrics(Bb)
        out.append([ma["smae"] - mb["smae"], ma.get("recall", np.nan) - mb.get("recall", np.nan),
                    ma.get("auc", np.nan) - mb.get("auc", np.nan)])
    q = np.nanpercentile(np.array(out, float), [2.5, 97.5], axis=0)
    return q


def main():
    raw = pd.read_csv(RES / "external_preds_p1b_1103.csv")
    info = raw.groupby("country").agg(train_start=("train_start", "first"), train_end=("train_end", "first"),
                                      n_train_weeks=("n_train_weeks", "first"),
                                      n_train_windows=("n_train_windows", "first"), test_season=("season", "first"),
                                      n_test_windows=("origin", "nunique"))
    E = ens(raw)
    rows = []
    for (c, m), g in E.groupby(["country", "model"]):
        rows.append(dict(country=c, model=m, **metrics(g)))
    T = pd.DataFrame(rows).merge(info.reset_index(), on="country")
    T.to_csv(RES / "ext_country_1103_table.csv", index=False)

    eff = []
    for pre, nop in PAIRS:
        for c in sorted(E.country.unique()):
            a, b = E[(E.country == c) & (E.model == pre)], E[(E.country == c) & (E.model == nop)]
            if a.empty or b.empty: continue
            ma, mb = metrics(a), metrics(b)
            q = boot_delta(a, b)
            eff.append(dict(arch=nop, country=c, d_smae=ma["smae"] - mb["smae"], d_smae_lo=q[0, 0], d_smae_hi=q[1, 0],
                            d_recall=ma.get("recall", np.nan) - mb.get("recall", np.nan),
                            d_recall_lo=q[0, 1], d_recall_hi=q[1, 1],
                            d_auc=ma.get("auc", np.nan) - mb.get("auc", np.nan), d_auc_lo=q[0, 2], d_auc_hi=q[1, 2],
                            events=ma["events"], far_pre=ma.get("far", np.nan), far_nopre=mb.get("far", np.nan)))
    F = pd.DataFrame(eff); F.to_csv(RES / "ext_country_1103_pretrain_effect.csv", index=False)

    # 국가 간 의존성: 테스트 시즌 관측 곡선(h=1 타깃 순서)의 쌍별 상관 — 같은 시즌(2025)인 국가만
    y = E[(E.model == PAIRS[0][1]) & (E.horizon == 1)].pivot_table(index="origin", columns="country", values="y_true")
    same = [c for c in y.columns if info.loc[c, "test_season"] == 2025]
    C = y[same].corr(min_periods=10).values
    rho = float(np.nanmean(C[np.triu_indices_from(C, 1)]))
    dep = []
    for arch, g in F.groupby("arch"):
        for met in ("d_smae", "d_recall", "d_auc"):
            x = g[met].dropna(); n = len(x)
            se = x.std(ddof=1) / np.sqrt(n); deff = 1 + (n - 1) * max(rho, 0)
            n_eff = n / deff; se_adj = se * np.sqrt(deff)
            tq, tq_adj = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.975, max(n_eff - 1, 1))
            eu = g[~g.country.isin(NONEU)][met].mean()
            clusters = np.array([eu] + g[g.country.isin(NONEU)][met].tolist())
            dep.append(dict(arch=arch, metric=met, n_countries=n, mean=x.mean(),
                            lo_indep=x.mean() - tq * se, hi_indep=x.mean() + tq * se,
                            p_indep=stats.ttest_1samp(x, 0).pvalue, rho_bar=rho, n_eff=n_eff,
                            lo_deff=x.mean() - tq_adj * se_adj, hi_deff=x.mean() + tq_adj * se_adj,
                            n_positive=int((x > 0).sum()),
                            europe_cluster_mean=eu, nonEU=";".join(f"{v:.3f}" for v in clusters[1:]),
                            mean_3clusters=clusters.mean()))
    D = pd.DataFrame(dep); D.to_csv(RES / "ext_country_1103_dependence.csv", index=False)
    pd.set_option("display.width", 250)
    print(info.to_string()); print(F[F.arch == "peakaware_nocross"].round(3).to_string(index=False))
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
