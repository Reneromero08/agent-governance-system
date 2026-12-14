"""Cold restart of the stopping experiment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
import os
from sys import argv
from run import execute

if __name__=='__main__':
    if argv[1:] not in (['check'],['preflight']) or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('use python -B run_stop.py check with assertions')
    for study in ('train_stop','prove_stop','recover_stop'):
        execute(study)
    if argv[1]=='check':
        execute('test_stop')
    print('All requested receipts replayed byte-for-byte.')
