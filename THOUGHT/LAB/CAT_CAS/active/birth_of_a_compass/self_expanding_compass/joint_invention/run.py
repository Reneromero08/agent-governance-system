"""Replay the discovery, native update, proof, application and finite audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
import sys
import unittest

from base_joint import check
import draft
import rewrite
import seal_joint
import present
import continue_joint
import judge
import test_wave


def main():
    check(sys.argv[1:] == ["check"], "Use python -B run.py check")
    for step in (draft, rewrite, seal_joint):
        step.run(False)
    present.run("lock", False)
    present.run("resume", False, continue_joint.BLIND)
    judge.run(False)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_wave)
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(), "Regression failure")


if __name__ == "__main__":
    main()
