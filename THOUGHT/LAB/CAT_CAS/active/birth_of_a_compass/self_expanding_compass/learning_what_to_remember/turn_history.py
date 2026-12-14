"""Verify oldest retained tasks with their original loader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from sys import argv
import package_history


if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from turn_cold import MODEL,latest
    from verify_reader import legacy
    legacy(36,latest,MODEL,mode,['turn_history.py','turn_cold.py'])
