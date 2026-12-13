"""Verify the source graph, rerun exact claims and optionally regenerate all purchases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
import argparse
import unittest

import wiring
import certificates
import check_kernel
import command_space
import evidence
import readers
import score_checks
import stability
import test_checks

PIN = "9717f8ea6fba10ebe6d5d2f48432a32b3002a96ec8cb9b4946234837a2c24c33"


def run(mode):
    graph = wiring.Measurements()
    graph.record(wiring.COMPASS/wiring.HOME.name/"proofs.json", PIN)
    graph.verify()
    wiring.verify()
    print("Verified", len(graph.pins), "input files", flush=True)
    if mode == "replay":
        readers.measure()
    command_space.report()
    score_checks.report()
    if mode != "check":
        evidence.report()
    certificates.report()
    stability.report()
    check_kernel.verify()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_checks)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "audit", "replay"))
    run(parser.parse_args().mode)
