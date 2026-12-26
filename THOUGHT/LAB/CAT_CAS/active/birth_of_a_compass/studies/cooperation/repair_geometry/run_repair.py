"""Replay the geometry, the two forecast locks and the independent audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
import argparse
import unittest

from repair_source import COMPASS, HOME, verify
import audit_repair
import cube
import freeze_repair
import freeze_support
import proof_repair
import score_repair
import score_support
import test_repair

PROOF = "c794b12b76eb3e039d17a523d14913b71d5c39e9931a9b17a2b5fd741eefa05f"


def run(full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PROOF)
    graph.verify()
    print("Verified", len(graph.pins), "pins", flush=True)
    cube.run()
    freeze_repair.run()
    score_repair.run()
    freeze_support.run()
    score_support.run()
    audit_repair.run()
    proof_repair.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_repair)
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
