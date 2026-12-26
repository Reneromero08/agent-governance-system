"""Rebuild the physical channel, induced signed symmetries and hidden word labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from collections import Counter
from functools import cache
from itertools import product
from math import comb

import numpy as np

from validation_source import check
from learner_repair import SCALE
from score_validation import G
from world_repair import physical, private


def symmetries():
    # For each isometry exhibit input and output relabelings which act
    # bijectively on the actual maps and realize its signed phase action.
    fs = {f: (bit, r) for bit, r, f in physical()}
    count = 0
    for direction, h, flip in product((1, -1), range(11), range(2)):
        def reflect(j):
            return j if direction == 1 else (7-j) % 11
        left = [reflect(i ^ (flip if i < 2 else 0)) for i in range(11)]
        right = [(h+reflect(j)) % 11 for j in range(11)]
        seen = set()
        for f, (bit, r) in fs.items():
            target = tuple(right[f[i]] for i in left)
            check(fs[target] == (bit ^ flip, (h+direction*r) % 11), "Unrealized action")
            seen.add(target)
        check(seen == fs.keys(), "Relabeling lost a physical map")
        indices = [(h+direction*r) % 11 for r in range(11)]
        check(np.array_equal(G[np.ix_(indices, indices)], G), "Gain matrix changed")
        count += 1
    check(all(set(np.flatnonzero(abs(row) == 256)) == {(i-2) % 11, (i+2) % 11}
              for i, row in enumerate(G)), "Strong graph")
    return count


@cache
def physical_words():
    # Independent enumeration using physical order, with step two on the
    # inferred cycle. Anchor at each of 11 locations before sorting codes.
    grid, keys = [], []
    for x in product((-1, 0, 1), repeat=11):
        if x.count(0) != 1 or sum(x):
            continue
        grid.append(x)
        keys.append(min(tuple(sign*x[(j+step*i) % 11] for i in range(11))
                        for j in range(11) for step in (-2, 2) for sign in (-1, 1)))
    by_key = {v: i for i, v in enumerate(sorted(set(keys)))}
    ids = np.array([by_key[x] for x in keys])
    check(Counter(Counter(ids.tolist()).values()) == {22: 16, 44: 55}, "Class sizes")
    return np.asarray(grid), ids


@cache
def clock():
    # Direct products from overlap counts. No tensor channel or pooling.
    labels = [s for s in range(2048) if s.bit_count() == 4]
    mass = np.zeros((330, 12), dtype=object)
    mass[:, 0] = 176
    for bit, r, f in physical():
        key = sum(1 << f[i] for i in (0, 2, 4, 6))
        j = labels.index(key)
        mass[j, 0] += 330
        mass[j, r+1] += (1-2*bit)*330
    base = 67**12
    lo, hi = [sum(comb(12, k)*a**k*(67-a)**(12-k) for k in range(3, 13))
              for a in (2, 30)]
    factors = {(h, l): hi**h*(base-hi)**(4-h)*lo**l*(base-lo)**(7-l)
               for h in range(5) for l in range(8)}
    a = np.empty((2048, 12), dtype=object)
    for z in range(2048):
        hist = {}
        for s, row in zip(labels, mass):
            key = (s & z).bit_count(), (z & ~s).bit_count()
            if key not in hist:
                hist[key] = row.copy()
            else:
                hist[key] += row
        a[z] = sum(factors[k]*v for k, v in hist.items())
    den = 352*330*base**11
    check(sum(a[:, 0]) == den and not any(a[:, 1:].sum(axis=0)), "Direct channel")
    arr = np.array([[x/den for x in row] for row in a])
    score = arr[:, 1:]/arr[:, :1]
    inc = np.rint((score @ np.linalg.inv(score.T @ arr[:, 1:]))*SCALE).astype(np.int64)
    return a, den, inc


def orient(p, s, data):
    # Undo the private naming here only. Picking the other endpoint at
    # one switch reverses every bias, so all phase coordinates share a sign.
    left, right = private(p)
    selected = [j for j, v in enumerate(left) if (s >> v) & 1]
    check(sorted(x//2 for x in selected) == [0, 1, 2, 3], "Ineffective probe")
    sign = (-1)**sum(selected)
    z = np.packbits(np.count_nonzero(data[:, right], axis=2) >= 3,
                    axis=1, bitorder="little").copy().view("<u2").ravel()
    return sign, z
