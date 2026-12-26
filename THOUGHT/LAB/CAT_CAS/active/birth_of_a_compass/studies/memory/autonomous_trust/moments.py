"""Find the first observation orders that identify individual and mixed classes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from itertools import combinations_with_replacement
from math import lcm

import numpy as np
import sympy as sp

from trust_source import HOME, PINS, check, digest, rows, seal, source_hashes
from cube import rank_mod
from freeze_guard import previous
from phase_code import alphabet
from validate_law import SCALE, group

P = 1000003
EXAMPLES = {
    2: ([1, 1], [0, 6]),
    4: ([12, 17, 18, 53, 55], [5, 30, 36, 44, 46]),
}


def channel(a):
    # Integer check of a left inverse existing for the affine sensor.
    # Even the rounded, pooled statistic can be debiased by a 12x12 inverse.
    m = np.vstack([np.full(len(a.a), SCALE), a.inc.T]).astype(object) @ a.a
    err = m - np.eye(12, dtype=object)*(SCALE*a.den)
    bound = max(abs(err).sum(1))
    check(not np.any(err[0]) and 2*bound < a.den, "Calibration or rounding")
    check(rank_mod(a.a % P) == rank_mod(m % P) == 12, "Lost observable axis")
    return (10**9*bound+a.den*SCALE-1)//(a.den*SCALE)


def tests():
    w, ids = alphabet()
    start = np.unique(ids, return_index=True)[1]
    v = w[start]
    mult = 44//np.bincount(ids)
    check(v.shape == (71, 11) and (np.diff(ids) >= 0).all(), "Order")
    c = np.stack([(v*np.roll(v, d, axis=1)).sum(1) for d in range(1, 6)], axis=1)
    check((c.sum(1) == -5).all() and len(set(map(tuple, c))) == 71, "Pair spectrum")
    # Inner products between means of (1,x) tensor powers, multiplied by 44.
    # Averaging over the second word makes the first representative arbitrary.
    base = 1+v@w.T
    k = [np.add.reduceat(base**h, start, axis=1)*mult for h in range(8)]
    ranks, unique, identified, kernels, monomials = [], [], [], {}, []
    mono = [np.full(71, 44, dtype=np.int64)]
    for h, a in enumerate(k):
        check((a == a.T).all(), "Non-symmetric")
        rank = rank_mod(a, P)
        ranks.append(rank)
        unique.append(len(set(map(tuple, a))))
        if h % 2:
            check((a == k[h-1]).all() if h == 1 else rank == ranks[-2], "Sign")
            identified.append(identified[-1])
            continue
        if h and h < 6:
            # Independent upper bound. All monomials, with repeats. An
            # average over a class lets us rotate the first index to zero.
            for part in combinations_with_replacement(range(11), h-1):
                row = w[:, (0, *part)].prod(1)
                mono.append(np.add.reduceat(row, start)*mult)
        if h < 6:
            ns = sp.Matrix(a.tolist()).nullspace()
            basis = np.array([[int(t*lcm(*(v.q for v in q))) for t in q] for q in ns],
                             dtype=np.int64)
            check(int(abs(basis).max()) < 10**5, "Integer product bound")
            check(rank_mod(basis) == len(ns) == 71-rank, "Kernel dimension")
            check(not (np.array(mono)@basis.T).any() and not (a@basis.T).any(), "Upper bound")
            check(rank_mod(mono) == rank, "Direct moment lower bound")
            check(not basis.sum(1).any(), "Probability normalization")
            monomials.append(len(mono))
            kernels[str(h)] = basis.tolist()
            identified.append(np.flatnonzero((basis == 0).all(0)).tolist())
        else:
            check(rank == 71, "Insufficient order")
            identified.append(list(range(71)))
    check(ranks == [1, 1, 5, 5, 31, 31, 71, 71], "Rank profile")
    check(unique == [1, 1]+[71]*6 and identified[:6] == [[]]*6, "Identification")
    # Check every class mean and its complete within-class second-moment matrix.
    cross = np.add.reduceat(w[:, :, None]*w[:, None, :], start, axis=0)*mult[:, None, None]
    ext = np.column_stack((np.full(71, 10), c, c[:, ::-1]))
    check(not np.add.reduceat(w, start, axis=0).any(), "Redraw")
    check(all(np.array_equal(cross[:, j], 4*np.roll(ext, j, axis=1))
              for j in range(11)), "Circulant")
    gap = ((c[:, None]-c[None, :])**2).sum(2)
    check(np.array_equal(gap == 0, np.eye(71, dtype=bool)), "Purity test")
    examples = []
    for h, (left, right) in EXAMPLES.items():
        delta = np.bincount(left, minlength=71)-np.bincount(right, minlength=71)
        check(sum(delta) == 0 and all(not (a@delta).any() for a in k[:h+2]), "Witness")
        diff = k[h+2]@delta
        i = int(np.flatnonzero(diff)[0])
        examples.append(dict(through=h+1, left=left, right=right, separates_at=h+2,
                             row=i, difference=int(diff[i])))
    return dict(rank=ranks, distinct=unique, identified=identified, kernels=kernels,
                prime=P, monomials=monomials, lag=c.tolist(), examples=examples,
                min_square_distance=int(gap[gap > 0].min()))


def run(write=False):
    result = tests()
    devices = rows("../forecast_validation/fleet.jsonl")
    result.update(rounding_ppb=channel(group(previous(devices[0]))),
                  hashes=source_hashes(HOME, [*PINS, "trust_source.py", "moments.py"]))
    seal("spectrum.json", result, write)
    print("Spectrum", result["rank"], digest("spectrum.json"), flush=True)
    return result
