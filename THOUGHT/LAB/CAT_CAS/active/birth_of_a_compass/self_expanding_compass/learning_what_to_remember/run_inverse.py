"""Replay induction, inversion, ancestral responses and both transfer panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_inverse.py check with assertions')
    if argv[1]=='check':
        for name in ('learn_inverse','inverse_cold','inverse_history'):
            launch(name,'check')
    launch('inverse_trial','record' if argv[1]=='collect' else 'check')
