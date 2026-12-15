"""제안 모델(Peak-Aware PatchTST, 루트 model.py의 실험용 구현)을 손실 대조 실험에 추가한다.

loss_zoo.py는 기본 백본 5종(DLinear·NLinear·LSTM·GRU·vanilla PatchTST)만 돌렸다.
논문의 제안 모델이 빠져 있었으므로, **같은 프로토콜·같은 nested 분할·같은 시드·같은 조건 목록**으로
Peak-Aware PatchTST를 학습해 같은 형식의 예측 파일을 만든다.

조건
  loss_zoo.conditions()의 13개 (A_mse · pinball 2 · 가중형 5종 × λ{0.4, 2.0})
  + proposed_L0.1 — model.py에 적힌 **제안 모델 본래 설정**(PEAK_AREA_WEIGHT=0.1).
    모델 비교(model_compare.py)에서 "우리 모델"은 이 조건을 뜻한다.

설정은 검증셋으로 사전에 고른 results/BEST_CONFIG.json(anchor + 다국가 사전학습)을 그대로 쓴다.
출력은 preds_losszoo_{proto}_pa.csv — 집계 단계가 preds_losszoo_{proto}*.csv를 모두 모으므로
eval_ext·posthoc·stats_infer에 자동으로 합류한다.

오래 걸리므로 조건 단위로 저장하고, 다시 실행하면 이미 끝난 조건은 건너뛴다.
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import protocol as P
from loss_zoo import conditions
from train import TrainConfig, run_config, RES

FAMILY = "peakaware"
NATIVE = ("proposed_L0.1", dict(loss_name="proposed", peak_area_weight=0.1))


def all_conditions():
    return conditions() + [NATIVE]


def main(proto=P.PRIMARY, seeds=(0, 1, 2), conds=None, tag="_pa"):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    ablation = {k: v for k, v in best.items() if k == "pretrain_sources"}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    out_p = RES / f"preds_losszoo_{proto}{tag}.csv"
    done = pd.read_csv(out_p) if out_p.exists() else pd.DataFrame()
    have = set(done.condition.unique()) if len(done) else set()
    todo = [(n, c) for n, c in all_conditions()
            if (conds is None or n in conds) and n not in have]
    print(f"프로토콜={proto} 모델={FAMILY} 시드={seeds} 남은 조건 {len(todo)}개 "
          f"(완료 {len(have)}개) 설정={best}", flush=True)
    parts = [done] if len(done) else []
    t0 = time.time()
    for cname, ckw in todo:
        t1 = time.time()
        tcfg = TrainConfig(**tkw, protocol=proto, nested_folds=True, **ckw)
        df = run_config(f"{FAMILY}__{cname}", ablation, tcfg=tcfg, seeds=seeds,
                        splits=("val", "cal", "test"))
        if len(df) == 0:
            print(f"  !! {cname} 빈 결과", flush=True)
            continue
        df["family"] = FAMILY; df["condition"] = cname
        df["loss"] = ckw["loss_name"]; df["lam"] = ckw.get("peak_area_weight", 0.0)
        df["q"] = ckw.get("pinball_q", np.nan); df["protocol"] = proto
        parts.append(df)
        pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
        te = df[df.split == "test"]
        print(f"  >> {FAMILY} {cname:16s} testMAE={np.abs(te.y_pred - te.y_true).mean():7.4f} "
              f"({time.time() - t1:.0f}s, 총 {time.time() - t0:.0f}s)", flush=True)
    print(f"저장 → {out_p.name}")


if __name__ == "__main__":
    proto = sys.argv[1] if len(sys.argv) > 1 else P.PRIMARY
    sd = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0, 1, 2)
    cd = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3].strip() else None
    main(proto, sd, cd)
