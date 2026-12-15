"""Wait for the three P0 retraining jobs, then run the paired evaluation once."""
import subprocess
import sys
import time
from pathlib import Path

from lag_p0_train_1105 import PROTO, complete
from loss_zoo import conditions
from train import RES


HERE = Path(__file__).resolve().parent
OUT = RES / "lag_p0_1105"


def expected():
    paths = []
    for condition, _ in conditions():
        for seed in range(5):
            paths.append((RES / f"preds_losszoo_{PROTO}_lag1105_patch_{condition}_s{seed}.csv",
                          [seed], [condition]))
    paths.append((RES / f"preds_losszoo_{PROTO}_colagnn.csv", range(3), ["A_mse"]))
    for arm in range(1, 5):
        for seed in range(5):
            paths.append((RES / f"preds_losszoo_{PROTO}_s2_cj_A{arm}_lag1105_s{seed}.csv",
                          [seed], ["C_pinball75"]))
    return paths


def main():
    all_paths = expected()
    OUT.mkdir(exist_ok=True)
    start = time.time()
    while True:
        present = sum(p.exists() and p.stat().st_size > 0 for p, _, _ in all_paths)
        status = f"{present}/{len(all_paths)} prediction files; elapsed {int((time.time()-start)/60)} min"
        (OUT / "watch_status.txt").write_text(status + "\n")
        print(status, flush=True)
        if present == len(all_paths):
            incomplete = [p.name for p, seeds, cond in all_paths if not complete(p, seeds, cond)]
            if not incomplete:
                break
            print("incomplete files:", incomplete[:8], flush=True)
        if time.time() - start > 24 * 3600:
            raise RuntimeError("24-hour watch limit reached")
        ps = subprocess.run(["pgrep", "-f", "[l]ag_p0_train_1105.py"], capture_output=True)
        if ps.returncode != 0:
            raise RuntimeError(f"training stopped before completion: {status}")
        time.sleep(60)
    print("All P0 predictions complete; starting paired evaluation", flush=True)
    with (OUT / "evaluation.log").open("w") as log:
        result = subprocess.run([sys.executable, "-u", str(HERE / "lag_p0_eval_1105.py")],
                                cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"paired evaluation failed (rc={result.returncode}); see evaluation.log")
    (OUT / "watch_status.txt").write_text("COMPLETE: paired evaluation saved\n")
    print("COMPLETE: paired evaluation saved", flush=True)


if __name__ == "__main__":
    main()
