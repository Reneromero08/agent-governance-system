"""Recheck the oldest protected responses after the new dispatch policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from sys import argv
import package_history


if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from authority_cold import NET,current
    from verify_reader import legacy
    legacy(30,current,NET,mode,['authority_history.py','authority_cold.py'])
