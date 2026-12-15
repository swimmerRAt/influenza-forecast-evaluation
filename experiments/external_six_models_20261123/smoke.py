"""Short GPU checks covering each architecture, width and pretraining path."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
MODELS=['PP-Former','PatchTST','TimeBridge','TimeMixer','ModernTCN','iTransformer']


def main():
    tasks=[(m,c,code) for m in MODELS for c,code in
           ([('c0','TW'),('c3','FR')] if m=='PP-Former' else [('c0','TW'),('c3','FR'),('c7','CH')])]
    pending=list(tasks);running={};passed=[]
    while pending or running:
        for slot in range(4):
            if slot in running or not pending:continue
            m,c,code=pending.pop(0);gpu=slot%2
            log=(ROOT/'logs'/f'smoke_{m}_{c}_{code}.log').open('w')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            p=subprocess.Popen([sys.executable,str(ROOT/'run_job.py'),'--smoke','--model',m,'--candidate',c,'--fold',code],env=env,stdout=log,stderr=subprocess.STDOUT)
            running[slot]=(p,m,c,code,log)
        for slot,(p,m,c,code,log) in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            log.close();del running[slot]
            if rc:
                for q,*_ in running.values():q.wait()
                raise RuntimeError(f'Smoke failed {m} {c} {code}: {rc}')
            job=f'{m}_{code}_{c}_s0'
            assert (ROOT/'smoke'/job/'complete.json').exists()
            passed.append(job);print('PASS',job,flush=True)
        if running:time.sleep(2)
    (ROOT/'smoke_report.json').write_text(json.dumps(dict(passed=True,jobs=passed),indent=2))


if __name__=='__main__':main()
