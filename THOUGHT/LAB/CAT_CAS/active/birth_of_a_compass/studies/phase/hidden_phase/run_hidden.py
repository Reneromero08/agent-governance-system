"""Verify the clock census, conditional tests and the frozen four-arm evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
import argparse
import unittest

from untagged import COMPASS, HOME, verify
import algebra
import audit_hidden
import measure
import moments
import proof_hidden
import test_hidden

PIN = "1657f6c1ddd2660d357f9ba380269aeea734abec6465c4814e71296059cd2f47"


def run(mode, full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PIN)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    if mode == "replay":
        measure.batch()
    measure.summary()
    moments.run()
    algebra.run()
    audit_hidden.run()
    proof_hidden.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_hidden)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    parser.add_argument("--formalgen", action="store_true", help="Run the wrapper with managed TMPDIR")
    args = parser.parse_args()
    run(args.mode, args.formalgen)
