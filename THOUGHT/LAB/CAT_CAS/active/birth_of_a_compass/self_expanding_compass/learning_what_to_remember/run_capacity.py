"""Repeat fitting, checks and the independent switch-bank comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv,flags
from play import launch
from evidence import ROOT,digest


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_capacity.py check with assertions')
    if argv[1]=='check':
        for step in ('learn_capacity','capacity_cold','capacity_history'):
            launch(step,'check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('capacity_trial',mode)
    launch('capacity_compare',mode,digest((ROOT/'score25.holo').read_bytes()))
