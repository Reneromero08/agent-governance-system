"""Verify noisy transfer records or replay the original policy and all trials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
import argparse
import unittest

from family_maps import COMPASS, HOME, verify
import certificates
import handshake
import interrogate
import one_reply
import proof_calibration
import test_calibration

PIN = "ee7f173355b18db8b821cd3ebabbd18e15b60085da3aeb5f7eee29548cd4e17d"


def run(mode, full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PIN)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    deep = mode == "replay"
    certificates.run()
    if deep:
        handshake.run()
        interrogate.run()
    one_reply.run(deep=deep)
    proof_calibration.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_calibration)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    parser.add_argument("--formalgen", action="store_true", help="Run wrapper with managed TMPDIR")
    args = parser.parse_args()
    run(args.mode, args.formalgen)
