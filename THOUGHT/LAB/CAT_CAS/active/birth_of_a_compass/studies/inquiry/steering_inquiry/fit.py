"""Fit a single shrinkage parameter from the anonymous paid training traces.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from hashlib import sha256
from math import prod, log2

from bank import HOME, PINS, NAMES, digest, encode, lines, read, seal, source_hashes, training
from learner import Model, check, row_patterns


def likelihoods(entry):
    purchases = entry["evidence"]
    models = [Model.start(purchases[:12], slope) for slope in range(5)]
    base = models[0].mass()
    for cols, bad in zip(entry["boards"], purchases[12:], strict=True):
        patterns = row_patterns(cols)
        models = [m.observe(patterns, bad) for m in models]
    return [m.mass() for m in models], base*64**48


def fit(write=False):
    terms, divisors = zip(*(likelihoods(item) for item in lines("training.jsonl")), strict=True)
    check(len(terms) == 96, "Incomplete training")
    joint = [prod(items) for items in zip(*terms, strict=True)]
    baseline = prod(divisors)
    best = max(range(5), key=joint.__getitem__)
    costs = [round((log2(baseline)-log2(value))/(96*48), 10) for value in joint]
    pins = source_hashes(HOME, [*PINS, *NAMES, "training.jsonl", "learner.py", "bank.py"])
    keys = [sha256(format(n, "x").encode()).hexdigest() for n in joint]
    report = dict(hashes=pins, agreements_quarters=best, likelihoods_sha256=keys,
                  bits_per_answer=costs, streams=96, used_for_fit=96*48, warm=96*12)
    seal("fit.json", encode(report), write)
    print("Fit", digest("fit.json"), best, costs, flush=True)
    return best


PIN = "d9fb8fceef4e89a8bc76666d08d15c11b4cd64c5cd8b6ad2d5e8ecd18c57851f"


def frozen():
    report = read("fit.json")
    check(digest("fit.json") == PIN and source_hashes(HOME, report["hashes"]) == report["hashes"],
          "Changed frozen model or inputs")
    return report["agreements_quarters"]
