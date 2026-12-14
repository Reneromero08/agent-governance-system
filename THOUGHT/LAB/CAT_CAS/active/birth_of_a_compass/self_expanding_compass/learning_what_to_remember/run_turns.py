"""Replay the frozen new reader and both scales in separate processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from sys import flags,argv
from play import launch


if __name__=='__main__':
    if flags.optimize or argv[1:]!=['check']:
        raise SystemExit('Use python -B run_turns.py check')
    for module in ('learn_turns','turn_cold','turn_history','turn_trials'):
        launch(module,'check')
