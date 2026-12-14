"""Run the writer, recovery, physical challenge and count in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from sys import argv,flags
from evidence import ROOT,digest
from play import launch


if __name__=='__main__':
    if argv[1:] not in (['check'],['collect'],['transfer']) or flags.optimize:
        raise SystemExit('use python -B run_spare.py check with assertions')
    if argv[1]=='check':
        launch('learn_short','check')
        launch('spare_cold','check')
    mode = 'record' if argv[1]=='collect' else 'check'
    launch('spare_trials',mode)
    launch('spare_judge',mode,digest((ROOT/'spare_choices.holo').read_bytes()))
    launch('spare_check',mode)
