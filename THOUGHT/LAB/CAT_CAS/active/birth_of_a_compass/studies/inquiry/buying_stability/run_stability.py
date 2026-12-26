"""Check the records or rebuild the full policies and paired experiments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
import argparse
import unittest

import possibilities
import ablation
import audit_trials
import buy
import deadline_trials
import edge_audit
import edges
import one_purchase
import pricing
import renewal
import synthesis
import test_stability
import timing_proof

PIN = "dccd99bb2e96b4a91a816cb7e59d2b5266cc767f6943238bc5320945f92ac9ef"


def run(mode):
    graph = possibilities.Measurements()
    graph.record(possibilities.COMPASS/possibilities.HOME.name/"proofs.json", PIN)
    graph.verify()
    possibilities.verify()
    possibilities.ready()
    print("Verified", len(graph.pins), "input files", flush=True)
    if mode == "replay":
        synthesis.compile_all()
        buy.measure()
        deadline_trials.measure()
    pricing.report()
    if mode != "check":
        audit_trials.report()
    ablation.report()
    renewal.report()
    edges.report()
    one_purchase.report()
    if mode != "check":
        edge_audit.report()
    timing_proof.report()
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_stability)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "audit", "replay"))
    run(parser.parse_args().mode)
