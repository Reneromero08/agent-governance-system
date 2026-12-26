"""Score matched decision records without hiding the small positive class.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
import numpy as np

from wiring import (HOME, N, POPULATIONS, REPS, REGIMES, check, digest, encode, lines,
                    read, seal, source_hashes)
from outcomes import profitable
from readers import ARMS

SEED = 6700000000
PIN = "6de591ea65d144d7b2163aa413b892a338f91f367f256940cb43e8d9221f34b3"


def metrics(record, truth):
    answer, cost, warnings, _ = record
    right = int(answer == truth)
    wrong = int(answer is not None and not right)
    return [right, wrong, int(answer is None), cost, int(warnings > 0), int(not warnings and wrong),
            640*(right-9*wrong)-cost]


def describe(arr, arms):
    result = {}
    for arm, row in zip(arms, arr.sum(axis=0).tolist(), strict=True):
        right, wrong, deferred, total, flags, silent, net = row
        result[arm] = dict(right=right, wrong=wrong, deferred=deferred, attempts=total,
                           mean_attempts=total/len(arr), warnings=flags, silent_errors=silent,
                           net=net/(640*len(arr)))
    return result


def compare(arr, arms, samples):
    blocks = arr.reshape(REPS, len(POPULATIONS), len(arms), -1).sum(axis=1)
    paired = {}
    for i, name in enumerate(arms[1:], 1):
        if name in ("seven", "cautious"):
            continue
        result = {}
        for field, column, scale in (("saved_packets", 3, -4), ("net_gain", 6, 640), ("correct_gain", 0, 1)):
            delta = blocks[:, 0, column]-blocks[:, i, column]
            norm = N*scale
            interval = np.quantile(delta[samples].sum(axis=1)/norm, [.025, .975])
            result[field] = dict(mean=float(delta.sum()/norm), interval=interval.tolist())
        delta = arr[:, i, 3]-arr[:, 0, 3]
        result["lower_equal_higher"] = [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())]
        paired[name] = result
    return paired


def report(write=False):
    check(digest("draws.json") == PIN and read("draws.json")["hashes"]["purchases.jsonl"] ==
          digest("purchases.jsonl"), "Different purchases")
    rows = {k: [] for k in REGIMES}
    positive = np.array([profitable(s) for s in POPULATIONS]*REPS)
    examples = {}
    for i, (j, *runs) in enumerate(lines("purchases.jsonl")):
        check(i == j, "Missing run")
        for k, group in zip(REGIMES, runs, strict=True):
            rows[k].append([metrics(r, positive[i]) for r in group])
            if k == "separate" and rows[k][-1][0][0] and rows[k][-1][3][5]:
                examples.setdefault("local_silent", i)
            if k == "moving" and rows[k][-1][0][5]:
                examples.setdefault("moving_silent", i)
    draws = np.random.default_rng(SEED).integers(REPS, size=(10000, REPS))
    result = {}
    for k, arms in ARMS.items():
        arr = np.asarray(rows[k], dtype=np.int64)
        check(arr.shape == (N, len(arms), 7), "Different data")
        result[k] = dict(all=describe(arr, arms), upgrade=describe(arr[positive], arms),
                         retain=describe(arr[~positive], arms), paired=compare(arr, arms, draws))
    trial = result["separate"]
    passed = (trial["all"]["flexible"]["wrong"] == 0 and trial["upgrade"]["flexible"]["right"] >= 288
              and trial["paired"]["early"]["saved_packets"]["interval"][0] > 0)
    hashes = source_hashes(HOME, ["score_checks.py", "draws.json"])
    record = dict(hashes=hashes, seed=SEED, examples=examples, results=result, passed=passed)
    seal("results.json", encode(record), write)
    print("Primary", passed, digest("results.json"), flush=True)
    return result
