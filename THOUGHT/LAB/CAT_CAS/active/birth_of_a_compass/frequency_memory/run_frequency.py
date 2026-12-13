"""Verify the evidence or regenerate the policy counts without replacing any record.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
import argparse
import unittest

import check_proofs
import counters
import floors
import frequency_study
import test_frequency
import witness
from history import COMPASS, HOME, verify

PIN = "f465dc5f6d5de282e823021575d692b49823e5cf361fd82e3b5dfa9a3208d97b"


def run(mode):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PIN)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    if mode != "check":
        frequency_study.run()
        witness.run()
        counters.run()
        floors.run(search=mode == "search")
    check_proofs.run()
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_frequency)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay", "search"))
    run(parser.parse_args().mode)
