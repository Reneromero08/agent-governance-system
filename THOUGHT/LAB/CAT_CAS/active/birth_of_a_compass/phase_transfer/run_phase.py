"""Check the evidence, or regenerate the exact policy, relays and generated histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
import argparse
import unittest

import basis
import book
import forecasts
import generate
import incidence
import loop
import phase_proof
import rays
import relay
import test_phase

PINS = {"proofs.json": "bb2d87a6d896aad9938e29c4a632139b6494e947d83b45d9adac4d30a99698df",
        "generation.json": "46443ab96615a7cdb79e592735d52b8ae9b10e8fa6d687e0ea61c25d9b50e4f7"}


def run(mode, full=False):
    g = basis.verify()
    for name, digest in PINS.items():
        g.record(basis.COMPASS/basis.HOME.name/name, digest)
    g.verify()
    print("Verified", len(g.pins), "pinned inputs and records", flush=True)
    incidence.run()
    rays.run()
    if mode == "replay":
        loop.run()
        book.run()
        test_phase.audit_book()
        forecasts.run()
        relay.run()
        generate.run()
    phase_proof.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_phase)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    g.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    parser.add_argument("--formalgen", action="store_true", help="Also run the wrapper with managed TMPDIR")
    options = parser.parse_args()
    run(options.mode, options.formalgen)
