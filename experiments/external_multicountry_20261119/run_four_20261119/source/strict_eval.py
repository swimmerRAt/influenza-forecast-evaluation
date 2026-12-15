"""엄격 재선택 평가 (리뷰 C2 대응, 2026-10-03) + 2025–26 단독 결과.

원래 분석은 PP-Former 구성과 튜닝 베이스라인 하이퍼파라미터를 **전 폴드의 tuning 시즌을 합쳐** 골랐다.
F3·F4·F5의 tuning 시즌은 F2·F3·F4의 test 시즌이므로, test 4개 중 3개가 선택에 노출됐다.
여기서는 같은 선택 규칙을 **폴드마다 자기 tuning 시즌만으로** 다시 적용한다.

S1 (주 분석) — 각 결정을 원래 규칙·원래 후보·원래 프로토콜 그대로, 합산만 폴드별로
  dropout (D9, P1, A_mse 3시드)   : 4폴드 모두 0.3 → 변화 없음 (아래 check_d9가 재확인)
  lookback (D26, 공통 검증점)     : 4폴드 모두 16주 → 변화 없음 (check_lookback)
  구조 (D25 단계 A, A_mse 3시드)   : 폴드별 승자 (d25_stageA.json의 폴드별 점수)
  손실 목적                        : 원래도 폴드별 (변화 없음)
  튜닝 베이스라인                  : strict_baselines.py 의 폴드별 재튜닝 (@strict)
S2 (민감도) — dropout 결정까지 현재 주 프로토콜(P1b)에서 폴드별로 다시 (D9 규칙)
  0.2를 고르는 폴드는 d2_* 계열에서 같은 단계 A 규칙으로 구조를 고른다.

비교는 원래 표 III·IV와 같은 공통 평가점(사전 지정 비교군 + 제안 모델, 3,941점)에서 한다.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, model_compare as MC, eval_ext as E
from train import RES
from statsmodels.stats.multitest import multipletests

PROTO = "P1b_realtime"
CELL = ["fold", "age_group", "horizon", "date"]
FOLDS = ["F2", "F3", "F4", "F5"]
OURS = R.OURS
TUNED = ["ridge_anchor_tuned", "lightgbm_anchor_tuned", "lightgbm_tuned"]


def _val_amse(fams, proto, ctx, seeds=(0, 1, 2)):
    """A_mse · 시드 앙상블의 폴드별 검증 mae_z (단계 A·D9 규칙)."""
    dl = R._load_dl(proto)
    dl = dl[dl.family.isin(fams) & (dl.condition == "A_mse") & dl.seed.isin(seeds)]
    e = R._ensemble(dl)
    v = e[e.split == "val"].copy()
    v["z"] = R._aez(v, ctx)
    return v.groupby(["family", "fold"]).z.mean().unstack()


def check_d9(ctx):
    t = _val_amse(["peakaware", "peakaware_drop3", "peakaware_ema", "peakaware_ema_drop3"], "P1_realtime", ctx)
    return t, t.idxmin().to_dict()


def check_d9_p1b(ctx):
    t = _val_amse(["peakaware", "peakaware_drop3"], PROTO, ctx)
    return t, t.idxmin().to_dict()


def check_lookback(e_val, pick, ctx):
    v = e_val.merge(pick[["family", "fold", "selected"]], on=["family", "fold"])
    v = v[v.condition == v.selected]
    a = v[v.family.isin(["peakaware_d3_amp", "peakaware_d3_log_L26"])].copy()
    cnt = a.groupby(CELL).family.nunique()
    keep = set(cnt[cnt == 2].index)
    a = a[pd.MultiIndex.from_frame(a[CELL]).isin(keep)]
    a["z"] = R._aez(a, ctx)
    t = a.groupby(["family", "fold"]).z.mean().unstack()
    return t, t.idxmin().to_dict(), len(a) // 2


def stage_a(prefix, ctx):
    t = _val_amse([f"peakaware_{prefix}_nocross", f"peakaware_{prefix}_nomulti"], PROTO, ctx)
    return t, t.idxmin().to_dict()


def _strict_baselines():
    b = pd.read_csv(RES / f"preds_baselines_{PROTO}_strict.csv")
    b["date"] = R._dates(b.date)
    b = b[b.split.isin(["cal", "test"])]
    b = b[R.KEYS + ["date", "y_true", "y_pred"]].copy()
    b["model_id"] = b.family + " / " + b.condition
    return b


def _compose(out, choice, name):
    """폴드별로 다른 model_id 행을 이어 붙여 하나의 '엄격 재선택' 모델을 만든다."""
    parts = []
    for f, mid in choice.items():
        x = out[(out.model_id == mid) & (out.fold == f)]
        assert len(x), (mid, f)
        parts.append(x)
    d = pd.concat(parts, ignore_index=True).copy()
    d["family"], d["condition"], d["model_id"] = name, "strict", f"{name} / strict"
    return d


def block_boot(te, a, b, ctx, n=4000, block=4, seed=0):
    """한 시즌 안에서 주(날짜) 단위 이동블록 부트스트랩 — Δ sMAE의 기술적 구간 (검정 아님)."""
    rng = np.random.default_rng(seed)
    x = te[te.model_id.isin([a, b])].copy()
    x["z"] = R._aez(x, ctx)
    w = x.pivot_table(index="date", columns="model_id", values="z", aggfunc="mean")
    cnt = x.pivot_table(index="date", columns="model_id", values="z", aggfunc="count")[a]
    dates = w.index.sort_values()
    da, db = w.loc[dates, a].values, w.loc[dates, b].values
    k = cnt.loc[dates].values
    T = len(dates)
    obs = float((da * k).sum() / k.sum() - (db * k).sum() / k.sum())
    draws = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, size=int(np.ceil(T / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in st])[:T]
        draws.append((da[idx] * k[idx]).sum() / k[idx].sum() - (db[idx] * k[idx]).sum() / k[idx].sum())
    return obs, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), T


def main():
    ctx = E._fold_ctx()
    out, pick, _ = R.build(PROTO)
    rep = {}

    # ---- 결정별 폴드 재확인
    t9, w9 = check_d9(ctx)
    rep["d9_P1"] = dict(scores=t9.round(4).to_dict(), winner=w9)
    t9b, w9b = check_d9_p1b(ctx)
    rep["d9_P1b"] = dict(scores=t9b.round(4).to_dict(), winner=w9b)
    tl, wl, nl = check_lookback(R._ensemble(R._load_dl(PROTO)).query("split == 'val'"), pick, ctx)
    rep["lookback"] = dict(scores=tl.round(4).to_dict(), winner=wl, shared_val_points=nl)
    ta, wa = stage_a("d3", ctx)
    rep["stageA_d3"] = dict(scores=ta.round(4).to_dict(), winner=wa)
    print(json.dumps(rep, indent=1, ensure_ascii=False))

    ens = {f: out[out.family == f].condition.str.extract(r"valsel@ens(\d)")[0].dropna().astype(int).max()
           for f in out.family.unique() if f.startswith("peakaware")}

    def vid(fam):
        return f"{fam} / valsel@ens{ens[fam]}"

    # ---- S1
    s1 = {f: vid(wa[f]) for f in FOLDS}
    # 1012 재실행: 새 패널에서 튜닝 시즌 점검이 dropout(F3–F5)·룩백(F4)에서 원본과 달랐다.
    # S1은 dropout 0.3·16주를 사전 설계값으로 고정하고 구조·손실만 폴드별로 고른다(원고 이탈 D12).
    rep["S1_fixed_design_check"] = dict(d9_all_drop3=all(w9[f] == "peakaware_drop3" for f in FOLDS),
                                        lookback_all_16=all(wl[f] == "peakaware_d3_amp" for f in FOLDS))
    models = [_compose(out, s1, "pp_strict_S1")]
    rep["S1_choice"] = s1

    # ---- S2 (d2 계열이 다 학습됐을 때만)
    try:
        tb, wb = stage_a("d2", ctx)
        s2 = {}
        for f in FOLDS:
            s2[f] = vid(wb[f]) if w9b[f] == "peakaware" else s1[f]
        if all(ens.get(m.split(" / ")[0], 0) == 5 for m in s2.values()):
            models.append(_compose(out, s2, "pp_strict_S2"))
            rep["S2_choice"] = s2
            rep["stageA_d2"] = dict(scores=tb.round(4).to_dict(), winner=wb)
        else:
            rep["S2_choice"] = f"미완: {s2}"
    except Exception as ex:
        rep["S2_choice"] = f"미완: {type(ex).__name__}: {ex}"

    # 1012 주분석: 폴드별 전면 선택 (docs/protocol_1011_perfold_full.md)
    fw = json.loads((RES / "full_select_stageA.json").read_text())["winner"]
    sfull = {f: vid(fw[f]) for f in FOLDS}
    models.append(_compose(out, sfull, "pp_full")); rep["FULL_choice"] = sfull

    sb = _strict_baselines()
    full = pd.concat([out] + models + [sb], ignore_index=True)

    # 공통 평가점은 원래 분석 그대로 (3,941점)
    te0 = out[out.split == "test"]
    full_ids = R._full_season_models(te0)
    keep = R._common_keep(te0[te0.model_id.isin(full_ids)])
    mask = pd.MultiIndex.from_frame(full[CELL]).isin(keep)
    d_c = full[(full.split != "test") | mask].copy(); d_c["seed"] = 0
    tec = d_c[d_c.split == "test"]
    n_pts = tec.groupby("model_id").size()
    base_n = int(n_pts[OURS])

    orig_comp = sorted(R._common_ids(te0) - {OURS})
    strict_ids = [m.model_id.iloc[0] for m in models] + sorted(sb.model_id.unique())
    for m in strict_ids:
        assert n_pts.get(m, 0) == base_n, (m, n_pts.get(m), base_n)

    M = MC.season_metrics(d_c[d_c.model_id.isin(orig_comp + [OURS] + strict_ids)], ctx)
    M.to_csv(RES / "strict_season_metrics.csv", index=False)
    rep["n_points"] = base_n

    # ---- 4시즌 비교: 원래 vs 엄격
    swap = {f"{t} / baseline": f"{t}@strict / baseline" for t in TUNED}
    comps_orig = [c for c in orig_comp]
    comps_strict = [swap.get(c, c) for c in orig_comp]

    def table(ours, comps):
        Rr = MC.compare(M[M.model_id.isin(comps + [ours])], ours)
        Rr = Rr[Rr.metric == "mae_z"].copy()
        Rr["p_holm_family"] = multipletests(Rr.p.fillna(1), method="holm")[1]
        return Rr

    res = {}
    have = {m.model_id.iloc[0] for m in models}
    for tag, ours, comps in [("orig", OURS, comps_orig), ("S1", "pp_strict_S1 / strict", comps_strict),
                             ("FULL", "pp_full / strict", comps_strict)] + (
            [("S2", "pp_strict_S2 / strict", comps_strict)] if "pp_strict_S2 / strict" in have else []):
        Rr = table(ours, comps)
        Rr.to_csv(RES / f"strict_compare_{tag}.csv", index=False)
        res[tag] = Rr
    season = M.pivot(index="model_id", columns="fold", values="mae_z")
    season["mean"] = season[FOLDS].mean(1)
    season.to_csv(RES / "strict_season_mae_z.csv")

    # ---- 2025–26 (F5) 단독 — 노출되지 않은 유일한 test 시즌
    f5 = M[M.fold == "F5"].set_index("model_id")
    f5 = f5[["mae_z", "mae", "rec_mfar", "far_mfar", "auc_cell", "high_bias_z", "pte"]].sort_values("mae_z")
    f5.to_csv(RES / "strict_F5_metrics.csv")
    te5 = tec[tec.fold == "F5"]
    boots = []
    for ours in [OURS, "pp_strict_S1 / strict", "pp_full / strict"]:
        for oth in ["ridge_anchor_tuned / baseline", "ridge_anchor_tuned@strict / baseline",
                    "lightgbm_anchor_tuned / baseline", "lightgbm_anchor_tuned@strict / baseline",
                    "colagnn / valsel@ens3", "lstm / valsel@ens5", "persistence / baseline"]:
            if oth in set(te5.model_id):
                d, lo, hi, T = block_boot(te5, ours, oth, ctx)
                boots.append(dict(ours=ours, comparator=oth, delta=d, lo=lo, hi=hi, weeks=T))
    pd.DataFrame(boots).to_csv(RES / "strict_F5_boot.csv", index=False)

    (RES / "strict_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    pd.set_option("display.width", 220, "display.max_rows", 80)
    print("\n== 시즌별 sMAE (공통점)")
    sel = [OURS, "pp_full / strict", "pp_strict_S1 / strict", "pp_strict_S2 / strict"] + [
        f"{t} / baseline" for t in TUNED] + [f"{t}@strict / baseline" for t in TUNED] + [
        "colagnn / valsel@ens3", "lstm / valsel@ens5", "persistence / baseline"]
    print(season.loc[[s for s in sel if s in season.index]].round(3).to_string())
    for tag, Rr in res.items():
        print(f"\n== {tag}: 주 종점 비교 (Holm 23)")
        print(Rr.sort_values("delta")[["comparator", "ours", "other", "delta", "lo", "hi", "p",
                                         "p_holm_family", "p_tost", "seasons_ours_better"]].round(3).to_string(index=False))
    print("\n== 2025–26 단독 (F5)")
    print(f5.round(3).head(15).to_string())
    print(pd.DataFrame(boots).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
