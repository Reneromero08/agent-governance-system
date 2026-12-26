"""Replay the model failure study from observations through Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
import argparse
import unittest

from origin_source import COMPASS, HOME, verify
import audit_origin
import freeze_origin
import freeze_partial
import proof_origin
import score_origin
import score_partial
import test_origin
import transfer_origin

PROOF = "802e34db9c9fd9b2639ad9f0ca4b66a4dd5276a9114d59929b6ac96ab1b573ac"


def run(full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PROOF)
    graph.verify()
    print("Verified", len(graph.pins), "pins", flush=True)
    freeze_origin.lock()
    transfer_origin.run()
    score_origin.run()
    freeze_partial.lock()
    score_partial.run()
    audit_origin.run()
    proof_origin.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_origin)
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
