"""Finish CPU reports once locked GPU outputs are available; no model selection."""
import subprocess
import sys
import time
import traceback
from common import *

def ready(arm):
    root=HERE/'arms'/arm;lock=root/'selection_locked.json'
    if not lock.exists():return False
    ids=js(lock)['evaluation_jobs']
    return bool(ids) and all((root/'jobs'/i/'evaluation_complete.json').exists() for i in ids)

def run(script,*args):
    subprocess.run([sys.executable,str(HERE/script),*args],cwd=ROOT,check=True)

def main():
    l3_done=(HERE/'summary/l3_table.csv').exists()
    while True:
        if ready('l3_pooled') and not l3_done:
            run('report.py','--part','l3');l3_done=True
        if all(ready(a) for a in VARIANTS+['l2_p0','l3_pooled']):
            state=js(HERE/'status.json')['state']
            if state not in ['training_and_evaluation_complete','complete']:
                time.sleep(10);continue
            run('report.py','--part','all');run('phase_analysis.py');run('finalize.py');break
        dump(HERE/'report_status.json',dict(state='waiting_for_locked_predictions',l3_report_complete=l3_done,updated=now()))
        time.sleep(15)

if __name__=='__main__':
    try:
        main()
    except Exception:
        dump(HERE/'report_status.json',dict(state='failed',updated=now(),traceback=traceback.format_exc()))
        raise
