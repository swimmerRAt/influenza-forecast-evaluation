"""시드 3·4 추가 학습 — 5시드 앙상블용 (사전등록 D10).

기존 파일(preds_losszoo_*)은 시드 0·1·2다. 같은 조건·같은 분할로 시드 두 개를 더 학습해
별도 파일에 저장한다. improve.py의 ensemble()이 모든 파일을 합쳐 평균하므로,
파일이 나뉘어 있어도 5시드 앙상블이 된다.

  기본 백본 5종  dl_baselines.main (loss_zoo와 동일 경로)
  제안 모델 2종  train.run_config (peakaware_zoo / improve_stage2와 동일 경로)

출력: preds_losszoo_{proto}_s34_{family}.csv  (family 열은 기존과 같은 이름을 쓴다)
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import dl_baselines as DB
from train import TrainConfig, run_config, RES
from loss_zoo import conditions

SEEDS = (3, 4)
DL = ("dlinear", "nlinear", "lstm", "gru", "patchtst_vanilla")
# 제안 모델 계열: family 이름 → (TrainConfig 추가, ablation 추가)
PA = {"peakaware": ({}, {}),
      "peakaware_drop3": ({}, dict(dropout=0.3)),
      # D14 최종 설정 (진폭 증강). 스트레스 검증 인자는 선택용이므로 시드 추가분에는 넣지 않는다.
      "peakaware_d3_amp": ({}, dict(dropout=0.3, _amp_aug=(0.75, 1.5)))}


def run(family, conds=None, proto="P1_realtime", seeds=SEEDS, tag=""):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    # peakaware 계열은 model.py 본래 설정(proposed_L0.1)을 추가로 갖는다 → 그 목록을 써야 한다
    import peakaware_zoo as PZ
    cmap = dict(PZ.all_conditions() if family in PA else conditions())
    todo = conds or list(cmap)
    # tag: 같은 family를 여러 프로세스가 나눠 돌릴 때 **반드시** 다르게 줄 것.
    # 같은 파일을 두 프로세스가 쓰면 나중에 끝난 쪽이 앞의 결과를 덮어쓴다(실제로 발생).
    out_p = RES / f"preds_losszoo_{proto}_s34_{family}{tag}.csv"
    done = pd.read_csv(out_p) if out_p.exists() else pd.DataFrame()
    have = set(done.condition.unique()) if len(done) else set()
    parts = [done] if len(done) else []
    t0 = time.time()
    for c in todo:
        if c in have:
            continue
        ckw = cmap[c]
        if family in PA:
            t_extra, ab_extra = PA[family]
            tcfg = TrainConfig(**{k: v for k, v in best.items() if k != "pretrain_sources"},
                               **t_extra, protocol=proto, nested_folds=True, **ckw)
            df = run_config(f"{family}__{c}",
                            {"pretrain_sources": best["pretrain_sources"], **ab_extra},
                            tcfg=tcfg, seeds=seeds, splits=("val", "cal", "test"))
        else:
            df = DB.main(names=[family], seeds=seeds,
                         base_cfg=dict(anchor=True, protocol=proto, nested_folds=True, **ckw),
                         splits=("val", "cal", "test"), save=False)
        if len(df) == 0:
            print(f"  !! {family}/{c} 빈 결과", flush=True); continue
        df["family"] = family; df["condition"] = c; df["loss"] = ckw["loss_name"]
        df["lam"] = ckw.get("peak_area_weight", 0.0); df["q"] = ckw.get("pinball_q", np.nan)
        df["protocol"] = proto; df["model"] = f"{family}__{c}"
        parts.append(df)
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        v = df[df.split == "val"]
        print(f"  >> {family:16s} {c:16s} valMAE={np.abs(v.y_pred - v.y_true).mean():.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"저장 → {out_p.name}")


if __name__ == "__main__":
    fam = sys.argv[1]
    cds = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2].strip() else None
    tg = sys.argv[3] if len(sys.argv) > 3 else ""
    sds = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else SEEDS
    run(fam, cds, seeds=sds, tag=tg)
