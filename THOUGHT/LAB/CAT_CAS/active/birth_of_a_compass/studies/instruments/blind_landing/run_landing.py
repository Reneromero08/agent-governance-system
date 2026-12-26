"""Verify the blind timing study from the registered sensor draws through the proofs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
import argparse
import unittest

from landing_source import COMPASS, HOME, verify
import forecasts
import population
import score_landing
import first_gain
import stop_forecasts
import stop_values
import timing
import audit_landing
import proof_landing
import test_landing

PROOF = "95a944f823a30f1757f53b37b1cef73fe625c927708fdbcb33229ebcf242878b"


def run(full=False):
    graph = verify()
    graph.record(COMPASS/HOME.name/"proofs.json", PROOF)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    forecasts.run()
    population.run()
    score_landing.run()
    first_gain.run()
    stop_forecasts.run()
    stop_values.run()
    timing.run()
    audit_landing.run()
    proof_landing.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_landing)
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
