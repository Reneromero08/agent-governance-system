"""Rebuild a thirteenth inherited instruction and test it in new worlds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from sys import argv,flags
from evidence import ROOT,digest
from play import launch


if __name__=='__main__':
    if argv[1:] not in (['check'],['collect'],['transfer']) or flags.optimize:
        raise SystemExit('use python -B run_guards.py check with assertions')
    if argv[1]=='check':
        launch('learn_guards','check')
        launch('guard_cold','check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('guard_sense',mode)
    launch('guard_score',mode,digest((ROOT/'guarded.holo').read_bytes()))
    launch('guard_limit',mode)
