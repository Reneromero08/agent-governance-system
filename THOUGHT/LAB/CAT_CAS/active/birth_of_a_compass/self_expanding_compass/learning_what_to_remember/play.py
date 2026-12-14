"""Run each write, recovery, policy and evaluation in a separate process.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
import os
from pathlib import Path
from resource import RUSAGE_CHILDREN,getrusage
import subprocess
from sys import executable,argv
from time import monotonic
from evidence import ROOT,digest


def launch(module,mode,*args):
    start = monotonic()
    before = getrusage(RUSAGE_CHILDREN)
    subprocess.run([executable,'-B','-u',module+'.py',mode,*args],check=True,cwd=ROOT,
                   env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                            OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
    now = getrusage(RUSAGE_CHILDREN)
    print(module,'wall',round(monotonic()-start,2),'cpu',round(
          now.ru_utime+now.ru_stime-before.ru_utime-before.ru_stime,2),
          'max_rss_kb_so_far',now.ru_maxrss,flush=True)


if __name__=='__main__':
    if argv[1:] not in (['check'],['collect'],['transfer']) or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B play.py check with assertions')
    if argv[1]=='check':
        for phase in ('write_memory','reborn','learn_trials','certify'):
            launch(phase,'check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('collect',mode)
    launch('judge',mode,digest((Path(ROOT)/'catalogue.holo').read_bytes()))
