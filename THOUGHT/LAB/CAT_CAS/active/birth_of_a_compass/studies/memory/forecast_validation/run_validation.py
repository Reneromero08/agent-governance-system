"""Replay every policy, class transfer, team allocation and independent audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
import argparse
import unittest

from validation_source import COMPASS, HOME, verify
import audit_transfer
import freeze_guard
import freeze_teams
import freeze_transfer
import freeze_validation
import proof_validation
import score_guard
import score_teams
import score_transfer
import score_validation
import test_validation

GUARDED = "300b37c1ac7caba9154f6224457f636f7b0df2abe70978022b3d2cdbee27a52d"


def run(full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"guarded.json", GUARDED)
    graph.verify()
    print("Verified", len(graph.pins), "input hashes", flush=True)
    freeze_validation.run()
    score_validation.run()
    freeze_transfer.run()
    score_transfer.run()
    freeze_teams.run()
    score_teams.run()
    audit_transfer.run()
    proof_validation.run(full=full)
    freeze_guard.run()
    score_guard.run()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_validation)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()
    print("Complete replay verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.add_argument("--formalgen", action="store_true")
    args = parser.parse_args()
    run(args.formalgen)
