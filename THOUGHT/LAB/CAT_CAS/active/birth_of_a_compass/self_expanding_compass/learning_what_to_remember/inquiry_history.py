"""Reevaluate original responses under the exact historical dependencies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
import package_history

if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from inquiry_cold import history
    history(mode)
