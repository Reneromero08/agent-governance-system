"""Run the training, recovery, kernel and transfer checks from cold processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from pathlib import Path
import subprocess
import sys
import os

HERE = Path(__file__).resolve().parent


def check():
    if sys.argv[1:]!=['check']:
        raise SystemExit('Use python -B run.py check')
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    for label in ('third_slot','word_check','recover_view','transfer_views','use_words'):
        subprocess.run([sys.executable,'-B','-u',label+'.py','check'],cwd=HERE,env=env,check=True)
    print('All packets reproduced byte-for-byte.')


if __name__=='__main__':
    check()
