"""Reproduce the locked lineage, independent audit and negative controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
import sys
import unittest

from bridge import check
import cycle


def replay():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for stage in ("train", "discover", "follow"):
        cycle.run(stage, False)
    import judge_joint
    import test_pair
    judge_joint.run(False)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_pair)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Test failures")


if __name__ == "__main__":
    replay()
