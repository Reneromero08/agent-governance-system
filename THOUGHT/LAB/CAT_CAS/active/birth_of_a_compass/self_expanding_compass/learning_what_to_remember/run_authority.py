"""Replay the learned trigger and policy, verified ancestry and protected tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_authority.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_authority','authority_cold','authority_history'):
            launch(name,'check')
    launch('authority_trial','record' if argv[1]=='collect' else 'check')
