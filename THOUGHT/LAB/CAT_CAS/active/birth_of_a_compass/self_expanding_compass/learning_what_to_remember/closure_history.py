"""Audit the previous readers with the pinned historical dependency and check the new state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from sys import argv
import archived_reader


if __name__=='__main__':
    archived_reader.main()
    from sensor_cold import historical
    historical('check')
    from closure_cold import historical as last
    last(argv[1])
