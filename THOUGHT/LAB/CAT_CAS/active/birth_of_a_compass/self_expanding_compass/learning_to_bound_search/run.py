"""Recompute both edits in fresh processes and require byte-identical packets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
STEPS = ('teach','learn_again','verify_bound','retention','seal','paid','evaluate_bound')


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime


def main():
    if sys.argv[1:]!=['check']:
        raise SystemExit('use python -B run.py check')
    if sys.flags.optimize:
        raise ValueError('Use Python with assertions')
    env = {**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1',
           'MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    if env.get('PYTHONOPTIMIZE'):
        raise ValueError('Assertions must stay enabled for the external verifier')
    for name in STEPS:
        start,cpu = monotonic(),child_cpu()
        subprocess.run([sys.executable,'-B','-u',name+'.py','check'],cwd=HERE,env=env,check=True)
        print(name,'cold check',round(child_cpu()-cpu,3),'cpu sec',
              round(monotonic()-start,3),'elapsed sec',flush=True)
    print('All edits, verifications and policies replayed byte-for-byte.')


if __name__=='__main__':
    main()
