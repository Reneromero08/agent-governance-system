"""Execute the instrument cycle with fresh worker processes, then score on unused preparations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
import argparse
import sys
import unittest

from ledger import HERE, check, decode, digest, filehash, ident, pack, pins, retain
from geometry import import_memory
from loop import MODES, cases, experiment, lengths, training
from evaluation import assess, comparisons

FILES = ("training.json", "Pulses.lean", "reader.py", "verifier.py", "loop.py",
         "run.py", "evaluation.py")


def run(write=False, retrain=False):
    if retrain:
        import learn
        learn.run()
    training()
    source = pins(*FILES)
    records, captures = {}, {}
    schedule = None
    for mode in MODES:
        print("Starting", mode, flush=True)
        raw, first, detail = experiment(mode, schedule)
        if mode == "learned":
            schedule = lengths(import_memory(raw, detail["final"]))
            retain("after_first.holo", first, write)
            retain("retained.holo", raw, write)
        captures[mode] = raw
        records[mode] = detail
        print("Committed decisions", mode, detail["final"], flush=True)
    check(source == pins(*FILES), "Controller changed during capture")
    record = dict(hashes={**source, **pins("after_first.holo", "retained.holo")},
                  conditions=cases(), modes=records, sham_lengths=schedule)
    key = retain("decisions.json", record, write)
    print("All choices committed before evaluation", key, flush=True)
    results = {k: assess(captures[k], records[k]) for k in MODES}
    result = dict(hashes={"decisions.json": key}, scores=results,
                  versus=comparisons(results, records))
    print("Scores", retain("results.json", result, write), flush=True)
    for k, r in results.items():
        print(k, r["open"], "sealed", r["sealed"]["terminal"], "cost", r["cost"])
    print("Pair comparisons", result["versus"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "record"))
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    run(args.mode == "record", args.retrain)
    if args.mode == "check":
        import test_loop
        check(unittest.TextTestRunner().run(
            unittest.defaultTestLoader.loadTestsFromModule(test_loop)).wasSuccessful(),
            "Regression checks failed")
