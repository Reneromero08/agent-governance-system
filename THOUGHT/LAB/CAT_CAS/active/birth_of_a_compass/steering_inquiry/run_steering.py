"""Check results, recalculate all independent audits or regenerate both measured cohorts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import unittest

import audit
import bank
import check_extra
import cover_score
import cover_stats
import cover_trials
import fit
import fresh
import one_bit
import proofs_steering
import relaxation
import score
import stats
import test_steering
import trials
import two_futures
from CAT_CAS._lib.compass_measurements import COMPASS, Measurements

PIN = "0b9589922fea2cf9aa993ceab3c1e2c0b5dc30c982c32ca951cb25081c0b49d7"


def run(mode):
    graph = Measurements()
    graph.record(COMPASS/bank.HOME.name/"signal.json", PIN)
    graph.verify()
    print("Verified", len(graph.pins), "measurement and source files", flush=True)
    bank.verify_inputs()
    proofs_steering.verify()
    fit.frozen()
    score.validate()
    cover_score.validate()
    if mode == "replay":
        bank.training()
        fit.fit()
        bank.acquire()
        trials.run()
        score.compare()
        fresh.acquire()
        cover_trials.run()
        cover_score.compare()
    with redirect_stdout(StringIO()):
        first = stats.summarize()
        second = cover_stats.report()
    print("Forecast primary", first["primary_pass"], "fair cover", second["fair_pass"],
          "scrambled transfer", second["scrambled_pass"])
    if mode in ("audit", "replay"):
        audit.audit()
        relaxation.run()
    check_extra.summaries()
    two_futures.verify()
    one_bit.verify()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_steering)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "audit", "replay"))
    run(parser.parse_args().mode)
