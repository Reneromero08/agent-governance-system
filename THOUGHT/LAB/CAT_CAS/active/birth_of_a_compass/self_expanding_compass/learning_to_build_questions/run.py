"""Independently reopen every artifact. Challenge scoring is a separate step.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
STEPS = ('train_menu','prove_menu','recover_menu','seal_menu','whole_support')


def execute(name):
    start = monotonic()
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable,'-B','-u',name+'.py','check'],cwd=HERE,env=env,check=True)
    done = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(name,'CPU',round(done.ru_utime+done.ru_stime-stats.ru_utime-stats.ru_stime,3),
          'elapsed',round(monotonic()-start,3),flush=True)


if __name__=='__main__':
    if sys.argv[1:] not in (['check'],['preflight']) or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B run.py check with assertions')
    for study in STEPS:
        execute(study)
    if sys.argv[1]=='check':
        execute('paid_v3')
    print('All requested receipts replayed byte-for-byte.')
