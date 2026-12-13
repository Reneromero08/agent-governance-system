"""Repeat the intervention, admission, cold trial and independent audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
import sys
import unittest

from lineage import check
from search_policy import acquire, checkpoint, score_policy, test_policy, transfer_policy


def replay():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for step in (acquire, checkpoint, transfer_policy, score_policy):
        print("Replay", step.__name__, flush=True)
        step.run(False)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_policy)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Regression failure")


if __name__ == "__main__":
    replay()
