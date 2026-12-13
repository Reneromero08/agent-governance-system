"""Check missing-time results or regenerate all paid panels byte for byte.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
import argparse
import unittest

from elapsed import COMPASS, HOME, verify
import alarm_ticks
import audit_ticks
import check_location
import gap_laws
import gap_trials
import location
import proof_ticks
import score_ticks
import test_ticks

PIN = "29463aa406a355400ce532ce21a833d58a68ed9029f977f76d6bbba26d0fe234"


def run(mode, full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PIN)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    if mode == "replay":
        gap_trials.batch()
        alarm_ticks.batch()
    score_ticks.run()
    location.run()
    check_location.run()
    gap_laws.run()
    alarm_ticks.report()
    audit_ticks.run()
    proof_ticks.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_ticks)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    parser.add_argument("--formalgen", action="store_true", help="Run the wrapper with managed TMPDIR")
    args = parser.parse_args()
    run(args.mode, args.formalgen)
