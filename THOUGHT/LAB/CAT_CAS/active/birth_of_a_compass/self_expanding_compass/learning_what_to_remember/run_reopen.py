"""Recompute the learned stop condition, recovery, traces and independent certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from sys import argv,flags
from evidence import ROOT,digest
from play import launch


if __name__=='__main__':
    if argv[1:] not in (['check'],['collect'],['transfer']) or flags.optimize:
        raise SystemExit('use python -B run_reopen.py check with assertions')
    if argv[1]=='check':
        launch('learn_stop','check')
        launch('stop_cold','check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('reopen_session',mode)
    launch('reopen_score',mode,digest((ROOT/'resumed.holo').read_bytes()))
