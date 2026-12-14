"""Recompute the artifacts in fresh processes with separate readout.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
import os
from pathlib import Path
import subprocess
from sys import argv,executable
from time import monotonic

if __name__=='__main__':
    if argv[1:] not in (['preflight'],['check']) or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B reproduce.py check with assertions')
    for name in ['train','prove','cold']+(['score'] if argv[1]=='check' else []):
        start = monotonic()
        subprocess.run([executable,'-B','-u',name+'.py','check'],check=True,
                       cwd=Path(__file__).resolve().parent,
                       env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
        print(name,'elapsed',round(monotonic()-start,2),flush=True)
