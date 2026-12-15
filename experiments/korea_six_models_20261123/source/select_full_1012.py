"""폴드별 전면 선택 단계 A (docs/protocol_1011_perfold_full.md).
8개 구조 계열의 A_mse·시드 0-2 앙상블을 튜닝 시즌 공유점에서 비교해 폴드별 최소 계열을 고른다."""
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import rank_p1b as R, eval_ext as E
from train import RES
PROTO = "P1b_realtime"
# 동점 시 우선순위 = 목록 순서 (단순한 쪽 먼저)
FAMS = [f"peakaware_{v}" for v in ("d3_nocross", "d3_nomulti", "d2_nocross", "d2_nomulti",
                                   "d3_nocross_L26", "d3_nomulti_L26", "d2_nocross_L26", "d2_nomulti_L26")]
CELL = ["fold", "age_group", "horizon", "date"]


def main():
    ctx = E._fold_ctx()
    dl = R._load_dl(PROTO)
    v = dl[dl.family.isin(FAMS) & (dl.condition == "A_mse") & dl.seed.isin([0, 1, 2]) & (dl.split == "val")]
    e = R._ensemble(v)
    have = sorted(e.family.unique()); assert set(have) == set(FAMS), set(FAMS) - set(have)
    cnt = e.groupby(CELL).family.nunique(); keep = set(cnt[cnt == len(FAMS)].index)
    e = e[pd.MultiIndex.from_frame(e[CELL]).isin(keep)].copy()
    e["z"] = R._aez(e, ctx)
    t = e.groupby(["family", "fold"]).z.mean().unstack().reindex(FAMS).round(4)
    win = {f: t[f].idxmin() for f in t.columns}           # idxmin 은 첫 최소(=우선순위 높은 쪽)
    out = dict(rule="docs/protocol_1011_perfold_full.md", shared_val_points=len(e) // len(FAMS),
               scores=t.to_dict(), winner=win)
    (RES / "full_select_stageA.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(t.to_string()); print(win)


if __name__ == "__main__":
    main()
