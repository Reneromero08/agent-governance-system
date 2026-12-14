"""Replay reader 34, formal conditions, small machines and fresh graph decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_support.py check')
    if argv[1]=='check':
        for name in ('learn_support','support_cold','support_history'):
            launch(name,'check')
    for name in ('support_transfer','support_graph'):
        launch(name,'record' if argv[1]=='collect' else 'check')
