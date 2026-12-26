"""Check the proofs and trials or perform a full two-panel replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
import argparse
import unittest

from sensor import COMPASS, HOME, verify
import audit_accounts
import collect
import fresh
import misreport
import proof_trust
import reserve
import score_reserve
import score_runs
import test_confidence

PIN = "93799e515a667f6370180e5e3894010d760b1c98b8b4a822e3189e79f59dc9af"


def run(mode, full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PIN)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    if mode == "replay":
        misreport.run()
        collect.run()
        fresh.run()
        reserve.run()
    score_runs.run()
    score_reserve.run()
    audit_accounts.run()
    proof_trust.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_confidence)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    parser.add_argument("--formalgen", action="store_true", help="Run the wrapper with managed TMPDIR")
    args = parser.parse_args()
    run(args.mode, args.formalgen)
