"""Check the recorded evidence or regenerate every measurement and comparison in memory.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
import argparse
import unittest

import atlas
import audit_memory
import audit_repair
import calibration
import handoff
import late
import message
import proofs
import repair
import tapes
import test_memory
from CAT_CAS._lib.compass_measurements import COMPASS, Measurements

PIN = "c5398b7af7f840a1324cd873525da6d336db9ebf1c2c44df767ed6dbea5ca46d"


def check(mode):
    graph = Measurements()
    graph.record(COMPASS/tapes.HOME.name/"proofs.json", PIN)
    graph.verify()
    print("Verified graph of", len(graph.pins), "files", flush=True)
    proofs.verify()
    if mode == "replay":
        tapes.measure()
        calibration.fit_bank()
        calibration.fit_bank(paid=True)
        handoff.run()
        message.prepare()
        late.compare()
    atlas.census()
    audit_memory.audit()
    repair.diagnose()
    audit_repair.audit()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_memory)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    graph.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "replay"))
    check(parser.parse_args().mode)
