"""사전학습 코퍼스 확장(설계 A) · 시드 확대(방법 3) 학습 (docs/protocol_1010_corpus_seeds.md).

설계
  base : 기존 코퍼스(pretrain_multi) — 단계 A 짝 비교용 재학습, 방법 3의 시드 5–9
  age  : 유럽 연령별 계열을 더한 코퍼스(pretrain_multi_age, src/build_corpus_age.py)
그 밖의 학습 절차는 improve_stage2.run 과 같다(BEST_CONFIG + VARIANTS[arch] + loss_zoo 조건, nested 폴드).

시드마다 저장하므로 중간에 멈춰도 같은 명령으로 이어서 돌릴 수 있다(이미 있는 (손실, 시드)는 건너뜀).
출력 results/preds_corpus_{proto}_{design}_{arch}{tag}.csv, family = pc_{design}_{arch}
(preds_losszoo_* 와 이름을 달리해 기존 집계 · Holm 집합이 읽지 않게 한다)

사용: python3 pp_corpus.py <design> <arch> <losses,csv> <seeds,csv> [tag]
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train import TrainConfig, run_config, RES
from loss_zoo import conditions
from improve_stage2 import VARIANTS

SOURCES = {"base": ["multi"], "age": ["multi_age"]}


def run(design, arch, conds, proto="P1b_realtime", seeds=(0,), tag=""):
    best = json.loads((RES / "BEST_CONFIG.json").read_text())
    t_extra, ab_extra = VARIANTS[arch]
    ablation = {**ab_extra, "pretrain_sources": SOURCES[design]}
    tkw = {k: v for k, v in best.items() if k != "pretrain_sources"}
    out_p = RES / f"preds_corpus_{proto}_{design}_{arch}{tag}.csv"
    parts = [pd.read_csv(out_p)] if out_p.exists() else []
    have = set(map(tuple, parts[0][["condition", "seed"]].drop_duplicates().values)) if parts else set()
    cmap, t0 = dict(conditions()), time.time()
    fam = f"pc_{design}_{arch}"
    for c in conds:
        for s in seeds:
            if (c, s) in have:
                continue
            tcfg = TrainConfig(**{**tkw, **t_extra, "protocol": proto, "nested_folds": True, **cmap[c]})
            df = run_config(f"{fam}__{c}", ablation, tcfg=tcfg, seeds=(s,), splits=("val", "cal", "test"))
            df["family"] = fam; df["condition"] = c; df["protocol"] = proto; df["design"] = design
            parts.append(df)
            pd.concat(parts, ignore_index=True).to_csv(out_p, index=False)
            v = df[df.split == "val"]
            print(f"  >> {fam} {c} seed={s} valMAE={np.abs(v.y_pred - v.y_true).mean():.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3].split(","),
        seeds=tuple(int(s) for s in sys.argv[4].split(",")), tag=sys.argv[5] if len(sys.argv) > 5 else "")
