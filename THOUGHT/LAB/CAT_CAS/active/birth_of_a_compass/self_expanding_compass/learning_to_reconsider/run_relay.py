"""Replay the learner, cold checks and prospective data in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
import os
from pathlib import Path
import subprocess
from sys import argv,executable


if __name__=='__main__':
    if argv[1:] not in (['check'],['preflight']) or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B run_relay.py check with assertions')
    for part in ['relay_fit','relay_cold']+(['relay_trials'] if argv[1]=='check' else []):
        subprocess.run([executable,'-B','-u',part+'.py','check'],check=True,
                       cwd=Path(__file__).resolve().parent,
                       env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
