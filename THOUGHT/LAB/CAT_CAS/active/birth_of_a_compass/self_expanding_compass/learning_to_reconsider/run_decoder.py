"""Rebuild the tenth instruction, restart, prove and retest.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_decoder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise the rule for accepting evidence from inherited preparations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite symbolic meters and reversible relays
"""
import os
from pathlib import Path
import subprocess
from sys import argv,executable

if __name__=='__main__':
    if argv[1:]!=['check'] or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B run_decoder.py check with assertions')
    for name in ('relearn','decision_cold','decision_cases'):
        subprocess.run([executable,'-B','-u',name+'.py','check'],check=True,
                       cwd=Path(__file__).resolve().parent,
                       env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
