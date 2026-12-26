"""Replay the third cohort, including historical fit and exhaustive policy verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_policy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
import argparse
import unittest

from validation_source import COMPASS, HOME, verify
import fit_policy
import freeze_policy
import score_policy
import test_policy

LOCK = "5bea0085ecf6857ab86ab25a83bd4f74c5c860afdfbd21cd2aa698d656884856"


def run():
    graph = verify()
    graph.record(COMPASS/HOME.name/"policy_results.json", LOCK)
    graph.verify()
    print("Verified", len(graph.pins), "input hashes", flush=True)
    fit_policy.run()
    freeze_policy.run()
    score_policy.run()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_policy)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()
    print("Policy replay verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.parse_args()
    run()
