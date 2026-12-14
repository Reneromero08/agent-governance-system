"""Relearn, cold-read, replay ancestry and measure fresh and archived comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_generation.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_generation','generation_cold','generation_history'):
            launch(name,'check')
    launch('generation_trial','record' if argv[1]=='collect' else 'check')
