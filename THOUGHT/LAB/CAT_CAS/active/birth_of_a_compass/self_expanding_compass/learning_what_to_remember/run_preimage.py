"""Reproduce the obstruction audit, training, proofs, historical retention and trials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_preimage.py check with assertions')
    if argv[1]=='check':
        for name in ('pair_obstruction','learn_preimage','preimage_cold','preimage_history'):
            launch(name,'check')
    launch('preimage_trial','record' if argv[1]=='collect' else 'check')
