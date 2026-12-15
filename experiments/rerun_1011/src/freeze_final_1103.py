"""JAEHONG Major 1: 최종 PP-Former 규칙 동결 (봉인 밖 새 주간을 받기 전에 실행).

동결 대상 (docs/protocol_1103_final_freeze.md §4)
  · 점예측: cj_A1–A4 × C_pinball75 × 시드 0–4 의 F5 가중치 20개, 균등 평균
            × F5 보정 시즌(2023–24)에서 고른 호라이즌별 배율 k(F5,h) (results/final_1012_k.json)
  · 경보: cj_A1–A4 × weight_hi_L0.4 × 시드 0–4 의 F5 가중치 20개, 균등 평균(보정 배율 없음)
          ≥ m · q75(F5 학습 ILI, 연령군별), m 은 F5 보정 시즌에서만 FAR 0.15 에 맞춘 값(fold-local)
  · 비교군: FROZEN_F5.json 의 Ridge-AT·GBM-AT·anchored GBM·persistence 설정
이 스크립트는 개발 패널(≤2026-10-05 봉인 개봉분 포함)만 읽는다. 새 주간은 읽지 않는다.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import _fold_ctx
import final_alarm_perfold_1102 as FA

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
CK = BASE / "checkpoints" / "F5"
OUT = RES / "FROZEN_FINAL_1103.json"


def ckpts(cond):
    files = []
    for a in (1, 2, 3, 4):
        f = sorted(CK.glob(f"peakaware_cj_A{a}__{cond}__*__s[0-4].pt"))
        stems = {p.name.rsplit("__s", 1)[0] for p in f}
        if len(f) != 5 or len(stems) != 1:
            raise ValueError(f"A{a} {cond}: expected one config x 5 seeds, got {[p.name for p in f]}")
        files += [str(p.relative_to(BASE)) for p in f]
    return files


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ctx = _fold_ctx(nested=True)
    k = json.loads((RES / "final_1012_k.json").read_text())
    ens = FA.load_alarm_ensemble()
    cal5 = ens[(ens.split == "cal") & (ens.fold == "F5")]
    m5 = FA.fit_threshold(cal5, ctx)
    ages = sorted({a for f, a in ctx if f == "F5"})
    frozen = dict(
        frozen_at=pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds"),
        fold="F5", protocol="P1b_realtime",
        point=dict(ckpts=ckpts("C_pinball75"), combine="equal mean over 4 variants x 5 seeds",
                   k_by_horizon={h: k[f"F5|{h}"] for h in (1, 2, 3, 4)}),
        alarm=dict(ckpts=ckpts("weight_hi_L0.4"), combine="equal mean, no calibration multiplier",
                   multiplier=m5, target_far=0.15, calibration_season="F5 cal only (fold-local)",
                   event_threshold_q75={a: float(ctx[("F5", a)]["alarm"]) for a in ages}),
        sd_for_smae={a: float(ctx[("F5", a)]["sd"]) for a in ages},
        comparators=json.loads((RES / "FROZEN_F5.json").read_text()),
    )
    frozen["comparators"].pop("pp", None); frozen["comparators"].pop("pp_name", None)
    OUT.write_text(json.dumps(frozen, indent=1, ensure_ascii=False))
    rows = [(str(OUT.relative_to(BASE)), sha(OUT))]
    rows += [(p, sha(BASE / p)) for p in frozen["point"]["ckpts"] + frozen["alarm"]["ckpts"]]
    for p in ("results/strict_baseline_params.json", "results/final_1012_k.json"):
        rows.append((p, sha(BASE / p)))
    man = RES / "FROZEN_FINAL_1103.sha256"
    man.write_text("".join(f"{h}  {p}\n" for p, h in rows))
    print(json.dumps({kk: v for kk, v in frozen.items() if kk not in ("point", "alarm")}, indent=1)[:800])
    print("alarm multiplier F5 fold-local:", m5, "| k:", frozen["point"]["k_by_horizon"])
    print("manifest", man, "sha256", sha(man))


if __name__ == "__main__":
    main()
