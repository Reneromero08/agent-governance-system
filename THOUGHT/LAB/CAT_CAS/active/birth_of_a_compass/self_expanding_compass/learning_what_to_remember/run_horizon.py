"""Regenerate the learning, identity, kernel and conditional-family receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv,flags
from play import launch
from evidence import digest,ROOT


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['transfer'],['collect']):
        raise SystemExit('Use python -B run_horizon.py check with assertions')
    if argv[1]=='check':
        for step in ('learn_horizon','horizon_cold','horizon_history','horizon_audit'):
            launch(step,'check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('horizon_trial',mode)
    launch('horizon_summary',mode,digest((ROOT/'score24.holo').read_bytes()))
