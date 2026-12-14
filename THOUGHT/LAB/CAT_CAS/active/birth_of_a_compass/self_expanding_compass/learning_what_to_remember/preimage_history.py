"""Cold replay of the original measurements after conditional query learning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from sys import argv
import package_history


if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from preimage_cold import MODEL,latest
    from verify_reader import legacy
    legacy(29,latest,MODEL,mode,['preimage_history.py','preimage_cold.py'])
