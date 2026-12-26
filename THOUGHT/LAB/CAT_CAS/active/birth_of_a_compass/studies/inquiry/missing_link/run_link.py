"""Replay a paid noisy search for the link between two anonymous cycles.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
import argparse
import unittest

from link_source import COMPASS, HOME, verify
import audit_links
import boundary
import joint_code
import proof_link
import test_link
import three_queries
import two_queries

PROOF = "be68a024e2ee46e0572b447538f2290a37919a6b0457ba787e64c2808a777027"


def run(full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PROOF)
    graph.verify()
    print("Verified", len(graph.pins), "pinned records", flush=True)
    two_queries.run()
    three_queries.run()
    audit_links.run()
    boundary.run()
    joint_code.run()
    proof_link.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_link)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()
    print("Complete replay verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.add_argument("--formalgen", action="store_true", help="Repeat FormalGen kernel check")
    args = parser.parse_args()
    run(args.formalgen)
