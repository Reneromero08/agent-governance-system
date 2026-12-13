"""Recover unthinned counts from exact thinned moments and exhibit an all-length alias.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from math import comb

import numpy as np

from elapsed import HOME, PINS, cases, check, encode, seal, source_hashes
from filter_ticks import RATES

MOD = 65537
PERIODS = (11, 22, 33)
DEPTH = 64


def inverse(matrix):
    n = len(matrix)
    a = np.column_stack([matrix, np.eye(n, dtype=np.int64)])
    for k in range(n):
        pivot = k+int(np.flatnonzero(a[k:, k])[0])
        a[[k, pivot]] = a[[pivot, k]]
        row = a[k]*pow(int(a[k, k]), -1, MOD) % MOD
        a = (a-a[:, k, None]*row) % MOD
        a[k] = row
    check(np.array_equal(a[:, :n], np.eye(n, dtype=np.int64)), "Bad inverse")
    return a[:, n:]


@cache
def decoder(p, r):
    # Explicit binomial expansion, independent of propagation below.
    weights = np.zeros((DEPTH, p), dtype=np.int64)
    for d in range(1, DEPTH+1):
        for a in range(d+1):
            count = comb(d, a)*r**a*(64-r)**(d-a)
            weights[d-1, (d+a) % p] += count*pow(64, -d, MOD) % MOD
    return weights % MOD, inverse(weights[:p] % MOD)


def laws(word, r):
    # The normalized high-bit moments are extracted by subtracting
    # the lower orders from observed probabilities on a known neighbor.
    # Integrate left and right from the common middle observation.
    x = np.array(word, dtype=np.int64)
    left = right = x
    prev, after = [], []
    for d in range(DEPTH):
        outs = []
        for w, sign in ((left, 1), (right, -1)):
            y = (64-r)*np.roll(w, sign)+r*np.roll(w, 2*sign)
            outs.append(y*pow(64, -1, MOD) % MOD)
        left, right = outs
        prev.append(left)
        after.append(right)
    factor = 66//len(x)
    a = np.array(prev[:33])
    b = np.array(after)
    return (b @ x)*factor % MOD, ((a*x) @ b[:33].T)*factor % MOD


def recover(pairs, triples):
    answers = []
    for p in PERIODS:
        for r in RATES:
            forward, backward = decoder(p, r)
            c = backward @ pairs[:p] % MOD
            if c[0] != 24 or np.any(c[1:] >= 24):
                continue
            if not np.array_equal((forward @ c) % MOD, pairs):
                continue
            m = (backward @ triples[:p, :p] % MOD) @ backward.T % MOD
            if np.all(m <= 24):
                answers.append((p, r, c, m))
    check(len(answers) == 1, "Nonunique exact grid")
    return answers[0]


def exact(word):
    x = np.array(word, dtype=np.int64)
    p = len(x)
    cols = (np.arange(p)[None, :]+np.arange(p)[:, None]) % p
    right = x[cols]
    left = x[(np.arange(p)[None, :]-np.arange(p)[:, None]) % p]
    return (right @ x)*(66//p), ((left*x) @ right.T)*(66//p)


def alias():
    # At step two the two parity classes never communicate.
    words = [[int((t//2+(t % 2)*k) % 11 < 4) for t in range(22)] for k in (0, 5)]
    traces, totals = [], []
    for word in words:
        check(len({tuple(word[i:]+word[:i]) for i in range(22)}) == 22, "Shorter period")
        paths = Counter(tuple(word[(t+2*i) % 22] for i in range(11)) for t in range(22))
        traces.append(paths)
        totals.append(sum((1+14*x)*(1+14*y) for x, y in zip(word, word[1:]+word[:1])))
    check(traces[0] == traces[1] and len(traces[0]) == 11, "Visible difference")
    den = 2*67**2
    check(11*totals[1] < den < 11*totals[0], "Same single-step decision")
    return dict(high=[[i for i, x in enumerate(w) if x] for w in words],
                uniform_traces=len(paths), single_numerators=totals, denominator=den)


def run(write=False):
    check(all(MOD % k for k in range(2, 257)), "Modulus")
    code = sha256()
    worked = 0
    for i, (_, _, word) in enumerate(cases()):
        c, m = exact(word)
        for rate in RATES:
            observed = laws(word, rate)
            p, r, recovered, higher = recover(*observed)
            check((len(word), rate) == (p, r) and np.array_equal(c, recovered)
                  and np.array_equal(m, higher), "Inverse")
            code.update(encode([i, p, r, recovered.tolist(), higher.tolist()]))
            worked += 1
    out = dict(hashes=source_hashes(HOME, [*PINS, "elapsed.py", "filter_ticks.py", "gap_laws.py"]),
               rates=RATES, recovered=worked, digest=code.hexdigest(), alias=alias(), modulus=MOD)
    seal("laws.json", out, write)
    print("Exact grid inversions", worked, "alias", out["alias"])
    return out
