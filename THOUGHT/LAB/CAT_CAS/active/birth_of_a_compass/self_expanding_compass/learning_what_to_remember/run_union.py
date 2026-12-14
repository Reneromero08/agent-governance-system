"""Run the write, proof, regression and precommitted trials in fresh interpreters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_union.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_union','union_cold','union_history'):
            launch(name,'check')
    launch('union_trial','record' if argv[1]=='collect' else 'check')
