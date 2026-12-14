"""Replay the new coordinates, independent hidden dynamics and binary cuts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from sys import argv,flags
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:] not in (['check'],['collect'],['transfer']):
        raise SystemExit('Use python -B run_joint_moves.py check')
    if argv[1]=='check':
        for name in ('learn_joint_moves','joint_cold','joint_history'):
            launch(name,'check')
    for name in ('joint_dynamics','joint_devices'):
        launch(name,'record' if argv[1]=='collect' else 'check')
