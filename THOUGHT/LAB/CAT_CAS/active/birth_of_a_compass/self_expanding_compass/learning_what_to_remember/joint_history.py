"""Reopen the oldest fixtures in the historically matching auditor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from sys import argv
import package_history


if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from joint_cold import MODEL,latest
    from verify_reader import legacy
    legacy(35,latest,MODEL,mode,['joint_history.py','joint_cold.py'])
