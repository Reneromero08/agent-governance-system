"""Check the writer, frozen history, live auditor and independent family transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['transfer']):
        raise SystemExit('Use python -B run_closure.py check with assertions')
    if argv[1]=='check':
        for step in ('learn_closure','closure_history','closure_cold'):
            launch(step,'check')
    launch('score_closure','check')
