"""Recalculate the reports, independently audit observations or regenerate the trials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
import argparse
import unittest

import audit_packets
import commands
import evaluation
import experiment
import geometry
import outcomes
import proofs
import source
import test_sampling
import trace_audit
import transfer
import transfer_score

PIN = "b5c565c91e1653578a7dd9554bf021f7387473a69f683101498bda7d744e20f5"


def run(mode):
    graph = source.Measurements()
    graph.record(source.COMPASS/source.HOME.name/"proofs.json", PIN)
    graph.verify()
    source.verify()
    print("Verified measurement graph", len(graph.pins), "files", flush=True)
    if mode == "replay":
        source.acquire()
        experiment.simulate()
        commands.run()
        transfer.measure()
    outcomes.report()
    evaluation.report()
    transfer_score.report()
    geometry.verify()
    if mode != "check":
        audit_packets.verify()
        trace_audit.verify()
    proofs.verify()
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_sampling)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "audit", "replay"))
    run(parser.parse_args().mode)
