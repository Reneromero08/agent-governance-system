"""Sequence separate writer, auditor, and downstream transfer processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from sys import argv,flags
from play import launch
from merge_cold import IDS


if __name__=='__main__':
    if argv[1:] not in (['check'],['transfer']) or flags.optimize:
        raise SystemExit('Use python -B run_memory.py check or transfer with assertions')
    if argv[1]=='check':
        for stage in (17,18,19):
            launch('learn_memory','check',str(stage),IDS[stage-1],IDS[stage-2])
        launch('archived_reader','check')
        launch('live_memory','check')
    launch('transfer_memory','check')
