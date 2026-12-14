"""Recompute the negative result, recovery, history and prospective controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['transfer']):
        raise SystemExit('Use python -B run_reliability.py check with assertions')
    if argv[1]=='check':
        for step in ('independent_runs','learn_devices','reliable_history','reliable_cold'):
            launch(step,'check')
    for step in ('retest_links','score_reliability'):
        launch(step,'check')
