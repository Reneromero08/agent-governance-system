"""Cold replay of the original measurements against the reader with an inverse.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from sys import argv
import package_history


if __name__=='__main__':
    mode = argv[1]
    argv[1] = 'check'
    package_history.main()
    from inverse_cold import NET,current
    from verify_reader import legacy
    legacy(28,current,NET,mode,['inverse_history.py','inverse_cold.py'])
