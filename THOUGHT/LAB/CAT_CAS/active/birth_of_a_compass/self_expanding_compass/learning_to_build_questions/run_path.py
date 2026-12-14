"""Reproduce the fifth reader and every evaluated population from cold processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
import os
from sys import argv
from run import execute

if __name__=='__main__':
    if argv[1:] not in (['check'],['preflight']) or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B run_path.py check with assertions')
    for study in ('train_path','prove_path','recover_path'):
        execute(study)
    if argv[1]=='check':
        execute('test_path')
    print('All requested receipts replayed byte-for-byte.')
