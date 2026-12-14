"""Reproduce fitting, retention, rank proof and direct projected question transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_regions.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_regions','region_cold','region_history'):
            launch(name,'check')
    launch('region_trial','record' if argv[1]=='collect' else 'check')
