"""P1b 전체 순위표 — 한 곳에서 다시 만든다 (D23에서 비교모델이 늘어남).

들어가는 모델
  · 통계·역학 비교군      preds_baselines_P1b_realtime.csv
  · 딥러닝 비교군         losszoo 계열 파일 (시드 앙상블 + 폴드별 검증 선택)
  · 저자 구현 비교군      Cola-GNN, TimesNet
  · 제안 모델 PP-Former   peakaware 계열

공통 평가점
  모델마다 산출 가능한 시점이 조금씩 다르다(창 길이·지연이 달라서).
  공통 (폴드, 연령군, 호라이즌, 날짜)에서만 비교한다.
  다만 **네 테스트 시즌을 모두 산출하는 모델**만으로 공통집합을 만든다 (D24).
  네 시즌은 논문이 선언한 분석 단위인데, 한 모델(ETS)이 F2를 못 내는 탓에
  전 모델의 공통집합이 세 시즌으로 줄어드는 것을 막기 위함이다.
  네 시즌을 못 채우는 모델은 자기가 가진 시즌에서 쌍대 검정으로만 보고한다.

용량·커널 후보를 가진 계열(D23)은 그 선택을 '조건'으로 취급해
폴드별 **검증 시즌** mae_z로 고른다. 테스트는 선택에 쓰지 않는다.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
import naming as N
from train import RES

KEYS = ["family", "condition", "fold", "age_group", "horizon", "target_idx", "split"]

# 후보를 '조건'으로 바꿔 검증에서 고르는 계열 (D23)
VARIANT = {"timesnet": ("timesnet", "d64"), "timesnet_w": ("timesnet", "d128")}

# 목적함수 선택 없이 순수 MSE로 학습한 판을 따로 남길 계열 (표 III·V의 행)
A_MSE_ALSO = {"peakaware", "peakaware_drop3", "peakaware_d3_amp"}

DROP_FAM = {"agegraph",          # 우리가 짠 것 — 저자 구현 Cola-GNN으로 대체 (D23)
            "serfling_ar"}       # 우리가 붙인 변형 — 공개 출처가 없다 (D23)


def _dates(s):
    """파일마다 '2022-10-24' 와 '2022-10-24 00:00:00' 가 섞여 있다. 자정으로 맞춘다."""
    return pd.to_datetime(s, format="mixed").dt.normalize()


def _load_dl(proto):
    parts = []
    use = KEYS + ["date", "y_true", "y_pred", "seed"]
    cat = {c: "category" for c in ("family", "condition", "fold", "age_group", "split")}
    for f in sorted(RES.glob(f"preds_losszoo_{proto}*.csv")):
        if ".bak" in f.name:          # 백업 파일 제외 (1012 재실행)
            continue
        for d in pd.read_csv(f, usecols=use, dtype=cat, chunksize=2_000_000):
            d = d[d.split.isin(["val", "cal", "test"])]
            if len(d):
                parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    for c in ("family", "condition", "split"):
        d[c] = d[c].astype(str)
    d["date"] = _dates(d.date)
    m = d.family.isin(VARIANT)
    if m.any():
        d.loc[m, "condition"] = d.loc[m, "family"].map(lambda f: VARIANT[f][1])
        d.loc[m, "family"] = d.loc[m, "family"].map(lambda f: VARIANT[f][0])
    d = d[~d.family.isin(DROP_FAM)]
    # 계열마다 시드 수가 다르다. 한 계열 안에서는 **가장 큰 앙상블**로 통일한다.
    # 시드 2개짜리 조건과 5개짜리 조건을 같은 후보군에 두면 선택이 앙상블 크기에
    # 좌우된다. 그 계열 최대 시드 수를 갖춘 조건만 후보로 남긴다.
    ns = d.groupby(["family", "condition"]).seed.nunique()
    keep = ns[ns == ns.groupby("family").transform("max")].index
    return d.set_index(["family", "condition"]).loc[keep.unique()].reset_index()


def _ensemble(d):
    """시드 평균. 모든 시드가 갖춰진 행만 남긴다."""
    n_seed = d.groupby(["family", "condition"]).seed.nunique()
    g = d.groupby(KEYS, observed=True).agg(
        date=("date", "first"), y_true=("y_true", "first"),
        y_pred=("y_pred", "mean"), k=("seed", "nunique")).reset_index()
    return g[g.k == [n_seed[(f, c)] for f, c in zip(g.family, g.condition)]].drop(columns="k")


def _aez(d, ctx):
    return (d.y_pred - d.y_true).abs() / np.array(
        [ctx[(f, a)]["sd"] for f, a in zip(d.fold, d.age_group)])


def _val_select(e, ctx):
    """폴드별 검증 mae_z 최소 조건. 동점이면 먼저 나온 조건."""
    v = e[e.split == "val"].copy()
    if len(v) == 0:
        return pd.DataFrame(columns=["family", "fold", "selected", "val_mae_z"])
    v["ae_z"] = _aez(v, ctx)
    s = v.groupby(["family", "fold", "condition"]).ae_z.mean().reset_index()
    order = {c: i for i, c in enumerate(e.condition.drop_duplicates())}
    s["ord"] = s.condition.map(order)
    p = s.sort_values(["family", "fold", "ae_z", "ord"]).groupby(["family", "fold"]).head(1)
    return p.rename(columns={"condition": "selected", "ae_z": "val_mae_z"}).drop(columns="ord")


def _full_season_models(te):
    """테스트 시즌을 전부 산출하는 모델만 공통집합 계산에 넣는다 (D24)."""
    n = te.fold.nunique()
    k = te.groupby("model_id").fold.nunique()
    return set(k[k == n].index)


# D27 (2026-09-26): 공통 평가점은 **사전 지정 비교군 + 제안 모델**로만 정한다.
# 개발용 PP-Former 변형(룩백 26주 등)까지 넣으면 그 변형이 못 내는 시점(F2 상승·정점 240점)이
# 모든 모델에서 빠져 제안 모델에 유리하게 치우쳤다(원고 0924판 표 III의 0.508·Δ−0.020).
OURS = "peakaware_d3_nomulti / valsel@ens5"   # 1012 재실행: d25_select 풀링 규칙이 nomulti 선택 (0.3911 vs 0.3932)
DEV_PREFIX = ("peakaware",)


def _common_ids(te, ours=OURS):
    """공통 평가점 계산에 참여하는 모델: 네 시즌을 모두 내는 비교군 + 제안 모델."""
    return {m for m in _full_season_models(te) if not m.startswith(DEV_PREFIX) or m == ours}


def _common_keep(te, ours=OURS):
    cell = ["fold", "age_group", "horizon", "date"]
    ids = _common_ids(te, ours)
    t = te[te.model_id.isin(ids)]
    cnt = t.groupby(cell).model_id.nunique()
    return set(cnt[cnt == len(ids)].index)


def build(proto="P1b_realtime"):
    ctx = E._fold_ctx()
    dl = _load_dl(proto)
    e = _ensemble(dl)
    pick = _val_select(e, ctx)
    kf = dl.groupby(["family", "condition"]).seed.nunique().groupby("family").min().astype(int)

    # 목적함수 선택 없이 순수 MSE로 학습한 판도 함께 낸다 (원고 표 III의 'squared-error' 행).
    # 제안 모델에만 붙인다. 비교모델까지 두 판씩 내면 순위표에 같은 이름이 두 번 나온다.
    a = e[(e.condition == "A_mse") & e.family.isin(A_MSE_ALSO)].copy()
    a["condition"] = "A_mse@ens" + a.family.map(kf).astype(str)

    sel = e.merge(pick[["family", "fold", "selected"]], on=["family", "fold"], how="left")
    # 검증 예측이 없는 계열(Cola-GNN)은 조건이 하나뿐이므로 그대로 쓴다
    sel["selected"] = sel.selected.fillna(sel.condition)
    got = sel[sel.condition == sel.selected].drop(columns="selected").copy()
    got["condition"] = "valsel@ens" + got.family.map(kf).astype(str)

    b = pd.read_csv(RES / f"preds_baselines_{proto}.csv")
    b["date"] = _dates(b.date)
    b = b[b.split.isin(["cal", "test"]) & ~b.family.isin(DROP_FAM)]
    b = b[KEYS + ["date", "y_true", "y_pred"]]

    out = pd.concat([got, a, b], ignore_index=True)
    out["model_id"] = out.family + " / " + out.condition
    return out, pick, ctx


def rank(proto="P1b_realtime", common=True, ours=OURS):
    out, pick, ctx = build(proto)
    te = out[out.split == "test"].copy()
    cell = ["fold", "age_group", "horizon", "date"]
    if common:
        te = te[te.model_id.isin(_full_season_models(te))]
        keep = _common_keep(te, ours)
        te = te[pd.MultiIndex.from_frame(te[cell]).isin(keep)]
    te["ae_z"] = _aez(te, ctx)
    season = te.groupby(["model_id", "fold"]).ae_z.mean().reset_index()
    r = (season.groupby("model_id").ae_z.mean().sort_values()
         .rename("mae_z").reset_index())
    r["display"] = [N.display(m.split(" / ")[0]) for m in r.model_id]
    return r, season, te, pick


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "P1b_realtime"
    r, season, te, pick = rank(p)
    pd.set_option("display.width", 200, "display.max_rows", 100)
    print(f"공통 평가점 {len(te)//r.model_id.nunique()}개 × 모델 {len(r)}개 "
          f"(시즌 {season.fold.nunique()}개)\n")
    print(r[["display", "model_id", "mae_z"]].to_string(index=False))
    r.to_csv(RES / f"rank_{p}.csv", index=False)
    season.to_csv(RES / f"rank_{p}_season.csv", index=False)
    print("\n=== 폴드별 검증 선택 ===")
    print(pick.pivot(index="family", columns="fold", values="selected").to_string())


# --------------------------------------------------------------- 전체 지표표
# 사전등록된 비교군만 Holm 보정 대상에 넣는다. 우리 모델의 개발 도중 구성과
# 구조 제거판은 표 V·VI에서 따로 다루므로 여기서 뺀다.
NOT_COMPARATOR = ("peakaware_abl_", "peakaware_d3_log", "peakaware_d3_L26",
                  "peakaware_d3_amp_wide", "peakaware_drop3", "peakaware_d3_amp / A_mse",
                  "peakaware / ")



def full(proto="P1b_realtime", ours=OURS):
    """원고 표 2·표 3의 원자료.

    순위표(M)는 **공통 평가점**에서만 만든다 — 모델마다 산출 가능한 시점이 달라
    그대로 평균내면 쉬운 구간을 많이 가진 모델이 유리해진다.
    쌍대 검정(R)은 제한 없이 만든다 — 검정은 두 모델이 **함께 가진** 시즌에서 하면 된다.
    네 시즌을 못 채우는 ETS도 이 경로로는 비교된다.
    공통 제한은 test에만 걸고 cal은 그대로 둔다 (cal은 경보 임계 추정용).
    """
    import model_compare as MC
    out, pick, ctx = build(proto)
    cell = ["fold", "age_group", "horizon", "date"]
    te = out[out.split == "test"]
    te = te[te.model_id.isin(_full_season_models(te))]
    keep = _common_keep(te, ours)
    mask = pd.MultiIndex.from_frame(out[cell]).isin(keep)
    d_c = out[(out.split != "test") | mask].copy(); d_c["seed"] = 0
    d_a = out.copy(); d_a["seed"] = 0
    M = MC.season_metrics(d_c, ctx)
    Ma = MC.season_metrics(d_a, ctx)
    Ma = Ma[~Ma.model_id.str.startswith(NOT_COMPARATOR) | (Ma.model_id == ours)]
    R = MC.compare(Ma, ours)
    return M, R, pick
