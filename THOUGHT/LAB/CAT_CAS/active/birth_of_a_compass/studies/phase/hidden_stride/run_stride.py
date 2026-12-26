"""Replay all panel, intervention, operation and proof checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
import argparse
import unittest

from stride_source import COMPASS, HOME, verify
import audit_stride
import freeze_stride
import freeze_tables
import population_stride
import proof_stride
import score_stride
import test_stride
import translate_stride

PROOF = "fe0860679940ae21acec8e55093ce965f7f2a5c5e1655df52ae35a1d87dd3ce1"


def run(full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PROOF)
    graph.verify()
    print("Verified", len(graph.pins), "pins", flush=True)
    freeze_stride.run()
    score_stride.run()
    population_stride.run()
    freeze_tables.run()
    translate_stride.run()
    audit_stride.run()
    proof_stride.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_stride)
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
