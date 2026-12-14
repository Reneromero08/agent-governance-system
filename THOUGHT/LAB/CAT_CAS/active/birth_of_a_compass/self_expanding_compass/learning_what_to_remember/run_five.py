"""Rebuild both policies before running the independent second-stage test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if argv[1:]!=['check'] or flags.optimize:
        raise SystemExit('use python -B run_five.py check with assertions')
    launch('five_plan','check')
    launch('five_judge','check')
