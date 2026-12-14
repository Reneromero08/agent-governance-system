"""Repeat inference, proof, history and the mixed sensor trial.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_law_growth.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_law_growth','law_cold','law_history'):
            launch(name,'check')
    launch('law_trial','record' if argv[1]=='collect' else 'check')
