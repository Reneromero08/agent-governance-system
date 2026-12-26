"""Replay the complete timing search, costs, deadlines, controls, and Lean certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
import argparse
import unittest

from cadence_source import COMPASS, HOME, verify
import cadence_plan
import ghost_reply
import local_rule
import mode_cost
import payoff_audit
import proof_cadence
import test_cadence
import time_prices
import verify_cost

PINS = {
    "proofs.json": "0090eb0ebaacc4045aa0808dd44d99fb92616737f5902baa05b15b0b1e5f49aa",
    "ghost.json": "c38dff7d90cea9f9b9b99d299706908228ad9965ecee4c811cadbb7fa357f535",
}


def run(full=False):
    graph = verify()
    for name, pin in PINS.items():
        graph.record(COMPASS/HOME.name/name, pin)
    graph.verify()
    print("Verified", len(graph.pins), "pinned inputs and records", flush=True)
    cadence_plan.run()
    mode_cost.run()
    verify_cost.run()
    payoff_audit.run()
    time_prices.run()
    local_rule.run()
    ghost_reply.run()
    proof_cadence.run(full=full)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_cadence)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.add_argument("--formalgen", action="store_true", help="Second kernel check with managed TMPDIR")
    args = parser.parse_args()
    run(args.formalgen)
