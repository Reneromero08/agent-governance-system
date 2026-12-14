"""Recover the older response checks from the new model in a clean process.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from sys import argv
import package_history


if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from loan_cold import NET,current
    from verify_reader import legacy
    legacy(32,current,NET,mode,['loan_history.py','loan_cold.py'])
