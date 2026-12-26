"""Check whether the family and six counters preserve every unspent action.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from collections import defaultdict
from functools import cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np

from history import (EDGES, HORIZON, HOME, MASKS, canonical, check, family, read, seal,
                     source_hashes)
from histograms import splits
from optimum import decision, solve
from protection import LOCK
from witness import details

# Each edge touches one even and one odd vertex. The clock therefore
# fixes the missing counts at 6 (even) and 7 (odd).
SIX = (0, 3, 5, 1, 2, 4)
CODES = np.array([sum(20**j for j, v in enumerate(SIX) if v in edge)
                  for edge in EDGES], dtype=np.int64)


@cache
def undo(p):
    labels = np.arange(4096, dtype=np.int64)
    return sum(((labels >> image) & 1) << e for e, image in enumerate(p))


def lift(flags, m, t):
    # Enumerate positive counts in canonical edge order, then label
    # both the counters and the decisions in the original coordinates.
    c, p = canonical(m)
    edges = [p.index(i) for i in c]
    code = splits(t, len(m)) @ CODES[edges]
    actions = undo(p)[flags[c]]
    return (code << 12) | actions


def collapse(result):
    sizes = []
    for t in range(HORIZON):
        grouped = defaultdict(list)
        for m in MASKS:
            if 0 < len(m) <= t or not (t or m):
                grouped[family(m)].append(m)
        raw, states = 0, 0
        for masks in grouped.values():
            packed = np.concatenate([lift(result["flags"][t], m, t) for m in masks])
            raw += len(packed)
            # Sort the counter and action words jointly. A counter with
            # two different decisions would remain twice after deduplication.
            keys = np.unique(packed) >> 12
            check((keys[1:] > keys[:-1]).all(), "Different actions for same counters")
            states += len(keys)
        check(raw == comb(t+11, 11), "Missing histograms")
        sizes.append([raw, states])
    check(sum(a for a, b in sizes) == result["total"], "Incomplete count")
    return sizes


def second_witness(s):
    # Exploratory converse. Same counters, different family.
    # It suffices to find a strict reversal among sorted prefixes.
    for t in range(2, 6):
        seen = {}
        for prefix in combinations_with_replacement(range(12), t):
            if any(decision(s, prefix[:i], e) for i, e in enumerate(prefix)):
                continue
            code = sum(int(CODES[e]) for e in prefix)
            for e in range(12):
                buy = decision(s, prefix, e)
                key = (code, e)
                if key in seen and buy != seen[key][0]:
                    other = seen[key][1]
                    pair = {}
                    for path in (other, prefix):
                        row = details(s, path, e)
                        if row["take"] != row["keep"]:
                            label = "buy" if row["take"] > row["keep"] else "wait"
                            pair[label] = dict(prefix=list(path), **row)
                    if len(pair) == 2:
                        check(family(other) != family(prefix), "Same survivors")
                        return dict(touches=[code//20**i % 20 for i in range(6)], cases=pair)
                else:
                    seen[key] = (buy, prefix)
    return None


def run(write=False):
    s = solve()
    check(s["digests"] == read("frequency.json")["policy_by_time"], "Different policy")
    pair = second_witness(s)
    sizes = collapse(s)
    print("Histograms and reduced states", sizes, flush=True)
    print("Fixed counters", pair, flush=True)
    files = [*LOCK, "witness.json", "counters.py"]
    record = dict(hashes=source_hashes(HOME, files), sizes=sizes, labels=SIX, witness=pair)
    seal("counters.json", record, write)
    return record
