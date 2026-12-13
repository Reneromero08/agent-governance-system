"""Replay the frozen second learning cycle from the original packet through verified transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import sys
import unittest

from origin import check
from closure import compare, evolve, judgment, proofchain, recovery, test_closure


def main():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for step in (evolve, compare, judgment, proofchain, recovery):
        print("Replaying", step.__name__, flush=True)
        step.run(False)
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_closure)
    outcome = unittest.TextTestRunner(verbosity=2).run(tests)
    check(outcome.wasSuccessful(), "Failed regression checks")


if __name__ == "__main__":
    main()
