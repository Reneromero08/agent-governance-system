"""Recompute the frozen comparisons or replay all measured histories and proofs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
import argparse
import unittest

from verify_future import verify
from assess import score
from forgetting import analyze
from probe_scores import score_probe
from transfer_clock import transfer
from bank import fresh
from ranking import fit
from matched import gather
import independent_future
import future_bank
import audit_probe
import test_future


def main(mode):
    if mode == "replay":
        fit(gather("train"))
        fit(gather("train", redacted=True))
        fresh()
        gather("test")
        gather("test", redacted=True)
        for split in ("train", "test"):
            independent_future.audit(split)
        future_bank.acquire()
        future_bank.choices()
        audit_probe.audit()
    score()
    analyze()
    score_probe()
    transfer()
    verify()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_future)
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    main(parser.parse_args().mode)
