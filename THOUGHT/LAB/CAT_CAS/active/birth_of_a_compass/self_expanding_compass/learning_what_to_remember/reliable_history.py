"""Load the exact historical dependency before the inherited constraints are evaluated.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from sys import argv
import archived_reader

if __name__=='__main__':
    archived_reader.main()
    import sensor_cold,closure_cold,reliable_cold
    sensor_cold.historical('check')
    closure_cold.historical('check')
    reliable_cold.history(argv[1])
