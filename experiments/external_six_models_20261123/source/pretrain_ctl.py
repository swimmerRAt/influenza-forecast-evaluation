"""한국 패널 사전학습 대조군 — 비교모델에도 같은 다국가 사전학습을 준다 (리뷰 대응 R2, 2026-10-02).

질문  PP-Former가 Ridge-AT와 대등해진 것이 구조 덕인가, 다국가 사전학습(추가 데이터) 덕인가?
      외부 18개국에서는 같은 사전학습을 LSTM·DLinear에 주면 차이가 사라졌다(표 VII 하단).
      같은 대조를 한국 주 결과에서도 한다.

대우는 기존 딥러닝 비교군과 동일
  손실 13종(loss_zoo.conditions) × 시드 0–4, 앵커 타깃, P1b, nested 폴드,
  폴드별 검증 시즌으로 손실 선택(rank_p1b._val_select와 같은 규칙).
  사전학습 절차는 PP-Former와 동일(dl_baselines._pretrain 참조).

출력은 **별도 파일**(preds_pretrainctl_*)이다. preds_losszoo_* 로 저장하면 rank_p1b가
비교군으로 읽어 공통 평가점과 Holm 보정 집합(사전 지정 23개)이 바뀐다. 이 대조군은 사전 지정
비교군이 아니므로 그 집합 밖에서, 같은 3,941개 공통 평가점 위에서만 평가한다(pretrain_ctl_eval.py).

사용  CUDA_VISIBLE_DEVICES=0 python3 pretrain_ctl.py lstm 0,1,2 _a
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import dl_baselines as DB
from train import RES
from loss_zoo import conditions

PROTO = "P1b_realtime"


def _done_elsewhere(family, cond, seeds, me):
    """다른 프로세스 파일에 이미 이 조건·시드가 모두 있으면 건너뛴다 (시드별로 나눠 돌릴 때)."""
    for f in RES.glob(f"preds_pretrainctl_{PROTO}_{family}*.csv"):
        if f == me:
            continue
        d = pd.read_csv(f, usecols=["condition", "seed"])
        if set(seeds) <= set(d[d.condition == cond].seed.unique()):
            return True
    return False


def run(family, seeds, tag=""):
    cmap = dict(conditions())
    out_p = RES / f"preds_pretrainctl_{PROTO}_{family}{tag}.csv"
    done = pd.read_csv(out_p) if out_p.exists() else pd.DataFrame()
    have = set(done.condition.unique()) if len(done) else set()
    parts = [done] if len(done) else []
    t0 = time.time()
    for c, ckw in cmap.items():
        if c in have or _done_elsewhere(family, c, seeds, out_p):
            continue
        df = DB.main(names=[family], seeds=seeds,
                     base_cfg=dict(anchor=True, protocol=PROTO, nested_folds=True,
                                   dl_pretrain=True, pretrain_sources=["multi"], **ckw),
                     splits=("val", "cal", "test"), save=False)
        if len(df) == 0:
            print(f"  !! {family}/{c} 빈 결과", flush=True); continue
        df["family"] = f"{family}_pre"; df["condition"] = c; df["loss"] = ckw["loss_name"]
        df["protocol"] = PROTO; df["model"] = f"{family}_pre__{c}"
        parts.append(df)
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        v = df[df.split == "val"]
        print(f"  >> {family}_pre {c:16s} valMAE={np.abs(v.y_pred - v.y_true).mean():.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"저장 → {out_p.name}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], tuple(int(s) for s in sys.argv[2].split(",")), sys.argv[3] if len(sys.argv) > 3 else "")
