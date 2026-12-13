"""Evaluate every four- and five-site intervention after the forecast lock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from fractions import Fraction as F
from functools import cache
from math import comb, factorial

import numpy as np

from stride_source import HOME, PANELS, TIMES, check, digest, read, rows, seal, source_hashes
from private_stride import TYPES, hidden
from relations import subset_masks, subsets

LOCK = "1489fe776ace5d207cb6c4e734996ab504f686371ed650c4a905d6ee1c8b7de9"
N = comb(22, 8)
SIZES = (4, 5)


def verify_lock():
    check(digest("frozen.json") == LOCK, "Forecast lock changed")
    inputs = read("frozen.json")["hashes"]
    check(source_hashes(HOME, inputs) == inputs, "Forecast inputs changed")


def maps(kind, left=range(11), right=range(11)):
    if kind == "Free":
        return "independent"
    if kind == "Shuffle":
        return "all"
    steps = {"Turn": [1], "Flip": [1, -1], "Stride": range(1, 11)}[kind]
    order = np.argsort(left).tolist()
    return sorted([[int(right[(a*x+b) % 11]) for x in order] for a in steps for b in range(11)])


def cardinality(family):
    if family == "independent":
        return 0
    if family == "all":
        return factorial(11)
    return len(family)


def distribution(family, k):
    # Integer histograms of the direct image of each input subset.
    size = comb(11, k)
    if family == "all":
        return np.ones((size, size), dtype=np.int64), size
    check(family and all(sorted(f) == list(range(11)) for f in family), "Invalid injection")
    address = np.full(2048, -1, dtype=int)
    address[subset_masks(k)] = np.arange(size)
    image = (1 << np.array(family)[:, np.array(subsets(k))]).sum(axis=2)
    labels = address[image]
    hist = np.bincount((labels+size*np.arange(size)).ravel(), minlength=size*size)
    return hist.reshape(size, size), len(family)


def chance(k):
    return F(comb(11, 8-k), N) if 0 <= k <= 8 else F()


BASE_NORM = sum(comb(11, j)*chance(j)**2 for j in range(12))


def square(data):
    x, den = data
    return F(int((x*x).sum()), len(x)*den**2)


def oracle_gain(table, k):
    if table is None:
        return F()
    # Half the blind words come from the other component. A four-site
    # input is the only tested size whose complement has the same size.
    other = F(1, comb(11, 8-k))
    norm = (square(table)+(3 if k == 4 else 1)*other)/4
    return norm+BASE_NORM-chance(k)-chance(8-k)


def score(truth, prediction, k):
    table = None if truth == "independent" else distribution(truth, k)
    best = oracle_gain(table, k)
    if prediction == "independent":
        return best, F()
    guess = distribution(prediction, k)
    if table is None:
        return best, -oracle_gain(guess, k)
    x, a = table
    y, b = guess
    delta = x*b-y*a
    loss = F(int((delta*delta).sum()), 4*len(x)*(a*b)**2)
    return best, best-loss


def joined():
    verify_lock()
    records = rows("forecasts.jsonl")
    check([(row["panel"], row["slot"]) for row in records] ==
          [(p, s) for p in range(PANELS) for s in range(5)], "All private cases")
    for row in records:
        p, s = row["panel"], row["slot"]
        kind, left, right = hidden(p, s)
        truth = maps(kind, left, right)
        for n, rec in zip(TIMES, row["checkpoints"], strict=True):
            check(rec["n"] == n and rec["cost"] == 264*n, "Sensor charge")
            yield p, s, kind, truth, rec


def run(write=False):
    counts = {}
    prices = {}
    assignments = []
    for p, s, kind, truth, rec in joined():
        n = rec["n"]
        key = (kind, n)
        record = counts.setdefault(key, dict(hits=[0]*4, sizes=[], ranks=[], refusals=0))
        record["sizes"].append(list(map(cardinality, rec["states"])))
        record["ranks"].append([v["rank"] for v in rec["spectra"]])
        record["refusals"] += sum(v["refusal"] is not None for v in rec["spectra"])
        if n == TIMES[-1]:
            assignments.append([p, s, kind])
        for j, family in enumerate(rec["states"]):
            record["hits"][j] += int(family == truth)
            for k in SIZES:
                best, gain = score(truth, family, k)
                check(gain <= best, "Above ceiling")
                price = prices.setdefault((kind, n, k), [F()]*5)
                price[j] += gain/PANELS
                if j == 0:
                    price[4] += best/PANELS
    summaries = []
    for kind in TYPES:
        for n in TIMES:
            q = {str(k): list(map(str, prices[kind, n, k])) for k in SIZES}
            summaries.append(dict(source=kind, n=n, gains=q, **counts[kind, n]))
    result = dict(hashes=source_hashes(HOME, ["frozen.json", "score_stride.py"]),
                  interventions=[comb(11, k) for k in SIZES], episodes=assignments,
                  columns=["count", "sites", "pairs", "triples", "oracle"], scores=summaries)
    seal("scores.json", result, write)
    return result
