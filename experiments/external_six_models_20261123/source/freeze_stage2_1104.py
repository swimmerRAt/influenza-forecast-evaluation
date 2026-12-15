"""2단계 동결 (docs/protocol_1103_final_freeze.md §3): 동일 조건 PatchTST·DLinear의 F5 규칙과 채점 스크립트를 고정한다.
새 주간 자료를 받기 전에 실행. 개발 자료(≤2026-10-05 개봉분 포함)만 읽는다.

모델별 고정 사항(PP-Former와 같은 규칙)
  · 점예측: 4변형 × 5시드 C_pinball75 F5 가중치 20개, 균등 평균 × k(F5,h) (F5 보정 시즌 sMAE 최소, m23_eval_1103.calibrate)
  · 경보: 4변형 × 5시드 weight_hi_L0.4 F5 가중치 20개, 균등 평균, F5 보정 시즌만으로 FAR 0.15에 맞춘 배수
출력: results/FROZEN_FINAL_1103_stage2.json, results/FROZEN_FINAL_1103_stage2.sha256
"""
import hashlib, json, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import eval_ext as E
import m23_eval_1103 as M

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
CK = BASE / "checkpoints" / "F5_dl"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ckpts(fam, cond):
    out = []
    for a in (1, 2, 3, 4):
        f = sorted(CK.glob(f"m69_{fam}_A{a}_{cond}__s[0-4].pt"))
        if len(f) != 5: raise ValueError(f"{fam} A{a} {cond}: {len(f)} files")
        out += [str(p.relative_to(BASE)) for p in f]
    return out


def main():
    ctx = E._fold_ctx()
    A = M.arm_files(); models = {}
    for nm, fam in (("PatchTST, matched", "patchtst_vanilla"), ("DLinear, matched", "dlinear")):
        kind, fams, files = A[{"patchtst_vanilla": "PatchTST matched", "dlinear": "DLinear matched"}[fam]]
        ep = M.load(fams, files, M.POINT); _, kfh = M.calibrate(ep, ctx)
        ea = M.load(fams, files, M.ALARM)
        mult = E._fit_thr_mult(ea[(ea.split == "cal") & (ea.fold == "F5")], ctx)
        models[nm] = dict(family=fam, point_ckpts=ckpts(fam, M.POINT), alarm_ckpts=ckpts(fam, M.ALARM),
                          k_by_horizon={h: kfh[("F5", h)] for h in (1, 2, 3, 4)}, alarm_multiplier=mult)
        print(nm, {h: kfh[("F5", h)] for h in (1, 2, 3, 4)}, "alarm mult", round(mult, 4))
    fz = dict(frozen_at=pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds"), fold="F5",
              protocol="P1b_realtime", models=models)
    out = RES / "FROZEN_FINAL_1103_stage2.json"; out.write_text(json.dumps(fz, indent=1, ensure_ascii=False))
    files = [out] + [BASE / p for m in models.values() for p in m["point_ckpts"] + m["alarm_ckpts"]] + \
            [BASE / "src" / "prospective_final_1103.py", BASE / "src" / "freeze_stage2_1104.py",
             RES / "FROZEN_FINAL_1103.json", RES / "FROZEN_FINAL_1103.sha256"]
    man = RES / "FROZEN_FINAL_1103_stage2.sha256"
    man.write_text("".join(f"{sha(f)}  {f.relative_to(BASE)}\n" for f in files))
    print("files hashed:", len(files), "| manifest sha256", sha(man))


if __name__ == "__main__":
    main()
