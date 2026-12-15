"""JAEHONG Major 5: fold-local 보정을 경보 주분석으로.

모델: 최종 PP 경보 앙상블(weight_hi E4, 보정 전 출력), 최종 PP 점예측(E4 pinball75 × k), 23개 사전지정 비교군.
규칙: fold-local = 그 테스트 시즌 바로 앞 보정 시즌만으로 FAR 0.15에 맞춘 임계 배수 (주분석)
      pooled     = 네 보정 시즌을 합쳐 맞춘 배수 (D8, 민감도)
사건 정의: y ≥ q75(그 폴드 학습 구간 ILI, 연령군별). KDCA 유행주의보(전 연령 ILI 기준)와 다르다.
지표(모델 × 시즌): recall, FAR, PPV, F1, 경보 빈도(경보 주 / 평가 주), 사건 수,
      첫 유행 경보 선행시간 lead_op = (실제 개시주 − 예측 개시주) + h, 개시 = 2주 연속 초과(eval_ext.PERSIST),
      미경보 개시(censored) 수와 '개시 이전 또는 당일 경보' 비율.
출력: results/alarm_foldlocal_1103_{season,summary,lead,thresholds}.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_1006 as V, eval_ext as E, rank_p1b as R
import final_alarm_perfold_1102 as FA
from train import RES

FOLDS = ("F2", "F3", "F4", "F5")
CELL = ["fold", "age_group", "horizon", "date"]
PP_ALARM, PP_POINT = "PP-Former final / alarm", "PP-Former final / point"


def final_point(ctx):
    dl = R._load_dl("P1b_realtime")
    arms = [f"peakaware_cj_A{i}" for i in (1, 2, 3, 4)]
    x = dl[dl.family.isin(arms) & (dl.condition == "C_pinball75") & dl.split.isin(["val", "cal", "test"])]
    e = R._ensemble(x)
    for c in ("fold", "age_group", "split"): e[c] = e[c].astype(str)
    f = e.groupby(["fold", "age_group", "horizon", "date", "split"], as_index=False) \
         .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    k = json.loads((RES / "final_1012_k.json").read_text())
    f["y_pred"] = f.y_pred * [k[f"{a}|{h}"] for a, h in zip(f.fold, f.horizon)]
    return f.assign(model_id=PP_POINT)


def ops(lab, al):
    tp = int((lab & al).sum()); fp = int((~lab & al).sum()); fn = int((lab & ~al).sum())
    rec = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    return dict(recall=rec, far=fp / max((~lab).sum(), 1), ppv=ppv,
                f1=2 * rec * ppv / (rec + ppv) if (tp and np.isfinite(ppv)) else np.nan,
                alarm_rate=float(al.mean()), events=int(lab.sum()), n=len(lab), n_alarm=int(al.sum()))


def lead_rows(g, mult, ctx, mid, rule):
    out = []
    for (fold, age, h), c in g.groupby(["fold", "age_group", "horizon"]):
        c = c.sort_values("date")
        thr = ctx[(fold, age)]["alarm"]
        oy = E._onset(c.y_true.values >= thr); op = E._onset(c.y_pred.values >= mult * thr)
        if oy is None:
            continue
        out.append(dict(model_id=mid, rule=rule, fold=fold, age_group=age, horizon=int(h),
                        onset_date=c.date.iloc[oy], censored=int(op is None),
                        lead_op=float(oy - op + h) if op is not None else np.nan))
    return out


def main():
    d, ctx, keep, _ = V.build_common()
    d["date"] = pd.to_datetime(d.date)
    alarm = FA.load_alarm_ensemble().assign(model_id=PP_ALARM)
    point = final_point(ctx)
    for x in (alarm, point):
        x["date"] = pd.to_datetime(x.date)
    comps = pd.read_csv(RES / "strict_compare_FULL.csv").comparator.tolist()
    cols = CELL + ["split", "y_true", "y_pred", "model_id"]
    allm = pd.concat([d[d.model_id.isin(comps)][cols], alarm[cols], point[cols]], ignore_index=True)
    te = allm[allm.split == "test"]
    te = te[pd.MultiIndex.from_frame(te[CELL]).isin(keep)]
    cal = allm[allm.split == "cal"]
    rows, leads, mults = [], [], []
    for mid in [PP_ALARM, PP_POINT] + comps:
        c_all, t_all = cal[cal.model_id == mid], te[te.model_id == mid]
        if t_all.fold.nunique() < 4:
            print("skip (seasons<4):", mid); continue
        m_pool = E._fit_thr_mult(c_all, ctx)
        for f in FOLDS:
            m_loc = E._fit_thr_mult(c_all[c_all.fold == f], ctx)
            g = t_all[t_all.fold == f]
            thr = np.array([ctx[(f, a)]["alarm"] for a in g.age_group])
            lab = g.y_true.values >= thr
            for rule, m in (("fold-local", m_loc), ("pooled", m_pool)):
                rows.append(dict(model_id=mid, rule=rule, fold=f, multiplier=m, **ops(lab, g.y_pred.values >= m * thr)))
                leads += lead_rows(g, m, ctx, mid, rule)
    S = pd.DataFrame(rows); L = pd.DataFrame(leads)
    S.to_csv(RES / "alarm_foldlocal_1103_season.csv", index=False)
    L.to_csv(RES / "alarm_foldlocal_1103_lead.csv", index=False)
    lead_sum = L.groupby(["model_id", "rule"]).agg(
        lead_median=("lead_op", "median"), lead_mean=("lead_op", "mean"),
        early_or_ontime=("lead_op", lambda s: float((s >= 0).sum() / len(s))),
        censored=("censored", "sum"), n_onsets=("censored", "size"))
    summ = S.groupby(["model_id", "rule"])[["recall", "far", "ppv", "f1", "alarm_rate"]].mean() \
            .join(S.groupby(["model_id", "rule"]).far.agg(far_min="min", far_max="max")).join(lead_sum)
    summ = summ.reset_index().sort_values(["rule", "recall"], ascending=[True, False])
    summ.to_csv(RES / "alarm_foldlocal_1103_summary.csv", index=False)
    thr = pd.DataFrame([dict(fold=f, age_group=a, q75_event_threshold=v["alarm"], sd=v["sd"])
                        for (f, a), v in ctx.items() if f in FOLDS])
    thr.to_csv(RES / "alarm_foldlocal_1103_thresholds.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ[summ.rule == "fold-local"].round(3).to_string(index=False))
    print(S[S.model_id.isin([PP_ALARM, PP_POINT])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
