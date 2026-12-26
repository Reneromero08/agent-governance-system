"""Replay the hidden order study, lift ambiguities, policy transfer and proof certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
import argparse
import unittest

from order_source import COMPASS, HOME, verify
import audit_order
import contrast
import lifts
import predictions
import private_panel
import proof_order
import score_order
import shape_certificate
import test_order
import transfer_order

PINS = {
    "proofs.json": "e7e13937f97c36dac38e38d1ef50cfa25a5ee267ec895588fc821b0c2571fd3d",
    "contrast.json": "cf97ef01e023ce3ad1d6f2f20349c0d51d6eee8ab4c414295365d6614a75c546",
}


def run(full=False):
    graph = verify()
    for name, pin in PINS.items():
        graph.record(COMPASS/HOME.name/name, pin)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    private_panel.run()
    predictions.run()
    score_order.run()
    contrast.run()
    lifts.run()
    transfer_order.run()
    shape_certificate.run()
    audit_order.run()
    proof_order.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_order)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()
    print("Complete replay verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.add_argument("--formalgen", action="store_true", help="Also repeat FormalGen kernel check")
    args = parser.parse_args()
    run(args.formalgen)
