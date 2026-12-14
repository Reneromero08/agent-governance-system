"""Rebuild an independent handoff with fixed routing, actions and external evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_four.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, cold five-bit selection in an independently authored public suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public bridge test with one paid follow-up action
"""
from sys import argv,flags
from play import launch
from four_judge import ORDERS


if __name__=='__main__':
    if argv[1:]!=['check'] or flags.optimize:
        raise SystemExit('use python -B run_four.py check with assertions')
    launch('four_choice','check')
    launch('four_play','check',ORDERS)
    launch('four_judge','check')
