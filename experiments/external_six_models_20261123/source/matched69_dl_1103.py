"""JAEHONG Major 2: 딥 비교군을 최종 PP-Former와 같은 조건으로 학습한다.

같게 맞추는 것
  · 데이터: 69-system(big)·40-system(bignh) 사전학습, A3/A4는 한국+외부 1:1 공동 미세조정
  · 4개 팔(A1–A4) × 시드 0–4 = 팔당 20개 network
  · 목적함수: 점예측 C_pinball75, 경보 weight_hi_L0.4
  · anchored target(BEST_CONFIG anchor=True), P1b_realtime, nested 폴드, 같은 사전학습 에폭·lr
보정·앙상블은 집계 스크립트(matched69_eval_1103.py)에서 PP-Former와 같은 코드로 적용한다.

출력: results/preds_m69_P1b_realtime_<fam>_A<i>_<cond>.csv
      (preds_losszoo_* 와 이름을 분리해 기존 순위·비교 스크립트에 섞이지 않게 한다.)
사용: python matched69_dl_1103.py <fam> <arm 1-4> <cond> [seeds=0,1,2,3,4]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import dl_baselines as DB
from loss_zoo import conditions
from train import RES

PROTO = "P1b_realtime"
ARMS = {1: dict(pretrain_sources=["big"]),
        2: dict(pretrain_sources=["bignh"]),
        3: dict(pretrain_sources=["big"], joint_src="big", joint_ratio=1.0),
        4: dict(pretrain_sources=["bignh"], joint_src="bignh", joint_ratio=1.0)}


def run(fam, arm, cond, seeds=(0, 1, 2, 3, 4)):
    ckw = dict(conditions())[cond]
    out = RES / f"preds_m69_{PROTO}_{fam}_A{arm}_{cond}.csv"
    if out.exists():
        print("exists", out.name); return
    cfg = dict(anchor=True, protocol=PROTO, nested_folds=True, dl_pretrain=True,
               save_tag=f"m69_{fam}_A{arm}_{cond}", **ARMS[arm], **ckw)
    t0 = time.time()
    df = DB.main(names=[fam], seeds=seeds, base_cfg=cfg, splits=("val", "cal", "test"), save=False)
    df["family"] = f"{fam}_m69_A{arm}"; df["condition"] = cond; df["protocol"] = PROTO
    df.to_csv(out, index=False)
    v = df[df.split == "val"]
    print(f">> {fam} A{arm} {cond} valMAE={np.abs(v.y_pred - v.y_true).mean():.4f} "
          f"({time.time()-t0:.0f}s) -> {out.name}", flush=True)


if __name__ == "__main__":
    fam, arm, cond = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    sd = tuple(int(s) for s in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, 1, 2, 3, 4)
    run(fam, arm, cond, sd)
