"""Verify the saved result, rebuild the audit or replay the entire consultation study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
import argparse
import unittest

import audit
import certify
import generate_worlds
import orders
import panels
import score
import summary
import test_consult
import worlds

PIN = "702e1062390bd057b72d93235732ddca79e110b3e2da61d603b52351c43e9c30"


def run(mode):
    graph = panels.Measurements()
    graph.record(panels.COMPASS/panels.HOME.name/"proofs.json", PIN)
    graph.verify()
    panels.verify_inputs()
    print("Verified", len(graph.pins), "files in the measurement graph", flush=True)
    if mode == "replay":
        orders.fit()
        panels.acquire()
        orders.freeze()
        score.score_trials()
    summary.report()
    worlds.verify()
    if mode != "check":
        audit.verify()
        generate_worlds.verify()
    else:
        panels.check(generate_worlds.recorded()["binary"] == [105, 150], "Wrong learned bit")
    certify.verify()
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_consult)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "audit", "replay"))
    run(parser.parse_args().mode)
