"""Score the two frozen banks in paired population blocks and account for the stability fee.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
import numpy as np

from possibilities import (FEE, HOME, POPULATIONS, REPS, check, digest, encode,
                           lines, read, seal, source_hashes)
from buy import ARMS
from trials import GENERATORS, N
from outcomes import profitable

PIN = "c2f2f4e7bcb62ae584b7d95e71808e122cf1381eb2148573124e4ac10695397c"


def summary(rows):
    result = {}
    for arm, row in zip(ARMS, rows.sum(axis=0).tolist(), strict=True):
        right, wrong, wait, commands, protected, panels, price, net = row
        n = len(rows)
        result[arm] = dict(right=right, wrong=wrong, deferred=wait, n=n, attempts=commands/n,
                           protected=protected/n, scouts=(commands-7*protected)/n,
                           panels=panels/n, price=price/n, score=net/(640*n))
    return result


def contrasts(rows, seed):
    block = rows.reshape(REPS, 70, len(ARMS), -1).sum(axis=1)
    samples = np.random.default_rng(seed).integers(REPS, size=(10000, REPS))
    result = {}
    for i, arm in enumerate(ARMS[1:], 1):
        measures = {}
        for name, field, scale in (("score", 7, 640), ("price_saved", 6, -1), ("protected_saved", 4, -1),
                                   ("attempts_saved", 3, -1), ("more_right", 0, 1)):
            delta = block[:, 0, field]-block[:, i, field]
            effect = delta[samples].sum(axis=1)/(N*scale)
            measures[name] = [float(delta.sum()/(N*scale)), *np.quantile(effect, [.025, .975]).tolist()]
        diff = rows[:, 0, 7]-rows[:, i, 7]
        measures["better_equal_worse"] = [int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())]
        result[arm] = measures
    return result


def assess(law):
    rows = []
    identical = 0
    truth = np.asarray([profitable(w) for w in POPULATIONS]*REPS)
    for j, (idx, *records) in enumerate(lines(law+".jsonl")):
        check(j == idx, "Missing trial")
        identical += int(records[0] == records[-1])
        batch = []
        for ans, attempts, protected, panels, trace in records:
            right = int(ans == truth[j])
            wrong = int(ans is not None and not right)
            price = attempts+FEE*protected
            check(attempts == len(trace)//4+6*protected, "Mispriced observation")
            batch.append([right, wrong, int(ans is None), attempts, protected, panels, price,
                          640*(right-9*wrong)-price])
        rows.append(batch)
    values = np.asarray(rows, dtype=np.int64)
    check(values.shape == (N, len(ARMS), 8), "Incomplete bank")
    paired = contrasts(values, GENERATORS[law]+2)
    whole = summary(values)
    useful = summary(values[truth])
    performance = (whole["adaptive"]["wrong"] == 0 and useful["adaptive"]["right"] >= 288
                   and all(paired[a]["score"][1] > 0 for a in ("seven", "finish")))
    return dict(all=whole, upgrade=useful, retain=summary(values[~truth]),
                paired=paired, passed=performance, partial_gain=paired["resolve"]["score"][1] > 0,
                identical_to_forgetting=identical)


def report(write=False):
    check(digest("observations.json") == PIN, "Changed study")
    links = read("observations.json")["hashes"]
    check(source_hashes(HOME, links) == links, "Changed purchases")
    record = {k: assess(k) for k in GENERATORS}
    hashes = source_hashes(HOME, ["observations.json", "pricing.py"])
    seal("results.json", encode(dict(hashes=hashes, results=record)), write)
    print("Score", digest("results.json"), {k: [r["passed"], r["partial_gain"]] for k, r in record.items()})
    return record
