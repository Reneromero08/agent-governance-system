"""Replay the historical parent with its actual pinned auditor, then check retention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from sys import argv
import archived_reader


if __name__=='__main__':
    archived_reader.main()
    from sensor_cold import historical
    historical(argv[1])
