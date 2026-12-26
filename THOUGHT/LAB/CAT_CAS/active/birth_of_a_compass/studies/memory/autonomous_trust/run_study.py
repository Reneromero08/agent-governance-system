"""Rebuild the registered trust comparison, then check the retrospective memory study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
import argparse
import unittest

from trust_source import HOME, COMPASS, check, digest, verify
import freeze_trust
import memory_trust
import observable
import replay_trust
import run_trust
import score_trust

OBS = "d52b0bcd61d0b330944786ef2c18f96bd19bba5c0b421bde555acd2e1978d4ac"
SCORES = "52dde77870c2d85fb98979001f13a900fdb6a08576364e9ce20e8fe893f4c2c2"
HANDOFF = "3d42f76cac613baa822b480e9b41369a9003051aeace8fcdb2736b468cf41ea2"
CERTIFIED = "53db7c071c58ca663fd4588c4345c2dc50faee9b684c020a2aff0d049ea44fbe"


def run(full=False, formalgen=False):
    run_trust.run()
    if full:
        freeze_trust.run()
    graph = verify()
    graph.record(COMPASS/HOME.name/"scores.json", SCORES)
    graph.record(COMPASS/HOME.name/"handoff.json", HANDOFF)
    graph.record(COMPASS/HOME.name/"certified.json", CERTIFIED)
    graph.verify()
    batch = replay_trust.replay()
    observable.run(batch)
    check(digest("observable.json") == OBS, "Unsealed observable")
    score_trust.run(batch, OBS)
    memory_trust.run(batch)
    import proof_trust
    import check_continuation
    import test_trust
    proof_trust.run(full=formalgen)
    check_continuation.run(full=formalgen)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_trust)
    check(unittest.TextTestRunner().run(suite).wasSuccessful(), "Regression failure")
    graph.verify()
    print("Scored study verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check",))
    parser.add_argument("--full", action="store_true", help="also regenerate blind choices")
    parser.add_argument("--formalgen", action="store_true", help="also recompile via FormalGen")
    args = parser.parse_args()
    run(args.full, args.formalgen)
